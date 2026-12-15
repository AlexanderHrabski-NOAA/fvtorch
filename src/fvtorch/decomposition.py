"""Domain decomposition: which rank owns which block, halo exchange, global reductions."""

import abc
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Self

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch import Tensor

from fvtorch.mesh import Mesh
from fvtorch.runtime import Runtime

# halos[d][side] lies beyond the low (side=0) or high (side=1) face along d; None if physical.
type Halos = tuple[tuple[Tensor | None, Tensor | None], ...]


@dataclass(frozen=True)
class _Message:
    """One halo slab exchanged with ``peer`` across face ``(d, side)`` of this block."""

    d: int
    side: int
    peer: int


@dataclass(frozen=True)
class PendingHalos:
    """Halo exchange in flight between `Decomposition.begin_halo_exchange` and
    `Decomposition.finish_halo_exchange`, the analogue of an array of MPI requests.

    Parameters
    ----------
    local : Halos
        Halos that need no message: the wrapped block's own cells across a periodic
        direction with one block, and None on physical faces and on faces awaiting a
        message.
    messages : tuple of _Message
        The faces whose halos arrive from another rank.
    sent : tuple of Tensor
        The edge slabs sent, one per message, kept alive until the sends complete.
    received : tuple of Tensor
        The receive buffers, one per message.
    works : tuple of torch.distributed.Work
        Requests to wait on before the buffers may be read.
    """

    local: Halos
    messages: tuple[_Message, ...]
    sent: tuple[Tensor, ...]
    received: tuple[Tensor, ...]
    works: tuple[dist.Work, ...]


class Decomposition(abc.ABC):
    """Split of the global domain into one block per rank, with halo exchange and global
    reductions.

    This is the only component of the numerics that communicates between ranks, and every
    communication it offers is autograd-aware. Subclasses define the topology through
    `rank` and `neighbor` and supply the reductions; the halo exchange is shared.

    Halos hold whatever is passed in, primitive variables in the solver. They cover the
    faces of the block that are not physical: faces shared with another rank's block, and
    the wrap-around faces of a periodic direction.

    Gradients follow one convention: the outputs every rank backpropagates are terms of a
    single objective, their sum over ranks, and each communication's backward pass is its
    exact adjoint. To differentiate a global sum, every rank backpropagates its own local
    term. A replicated value, such as the result of `max` or `sum`, counts once per rank
    that backpropagates it. Backward passes are collective: every rank must backpropagate
    through the same communications in the same order.

    Attributes
    ----------
    mesh : Mesh
        This rank's block, in global coordinates.
    """

    mesh: Mesh

    @property
    @abc.abstractmethod
    def rank(self) -> int:
        """Index of this process."""

    @abc.abstractmethod
    def neighbor(self, d: int, side: int) -> int | None:
        """Rank owning the cells beyond the low (``side=0``) or high (``side=1``) face
        along ``d``.

        This rank itself across a periodic direction with a single block, and None exactly
        when the face is physical (`fvtorch.mesh.Mesh.physical`).
        """

    @abc.abstractmethod
    def max(self, x: Tensor) -> Tensor:
        """Largest element of ``x`` over all ranks, a 0-dim tensor."""

    @abc.abstractmethod
    def sum(self, x: Tensor) -> Tensor:
        """Sum of the elements of ``x`` over all ranks, a 0-dim tensor."""

    def begin_halo_exchange(self, W: Tensor, ng: int) -> PendingHalos:
        """Start the halo exchange in every direction at once.

        The directions are independent because the scheme never needs corner cells. All
        messages are posted in one batch, receives first.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            State on the block's interior cells, without ghost cells. The block needs at
            least ``ng`` cells in every direction with a halo.
        ng : int
            Halo width.

        Returns
        -------
        PendingHalos
            Pass it to `finish_halo_exchange` before reading any halo.
        """
        mesh = self.mesh
        local, messages, sent = [], [], []
        for d in range(mesh.ndim):
            pair: list[Tensor | None] = []
            for side in (0, 1):
                peer = self.neighbor(d, side)
                if peer == self.rank:
                    # Wrapping onto itself: the low halo is the block's own high edge.
                    pair.append(W[mesh.edge(d, 1 - side, ng)])
                    continue
                pair.append(None)
                if peer is not None:
                    messages.append(_Message(d, side, peer))
                    # Communication needs contiguous memory; edges off the last axis are not.
                    sent.append(W[mesh.edge(d, side, ng)].contiguous())
            local.append((pair[0], pair[1]))
        received, works = _post(messages, sent)
        return PendingHalos(tuple(local), tuple(messages), tuple(sent), received, works)

    def finish_halo_exchange(self, pending: PendingHalos) -> Halos:
        """Wait for the messages of a halo exchange and return every halo.

        Gradients flow back to the ranks that sent each halo, in a collective backward
        pass (see the class notes on gradients).

        Parameters
        ----------
        pending : PendingHalos
            The exchange returned by `begin_halo_exchange`.

        Returns
        -------
        Halos
            ``halos[d][side]`` has ``ng`` cells along ``d`` and the block's cells along
            every other direction, the shape of a boundary ghost slab, or is None on a
            physical face.
        """
        halos = [list(pair) for pair in pending.local]
        if pending.messages:
            received = _HaloTransfer.apply(
                pending.messages, pending.works, *pending.sent, *pending.received
            )
            for message, halo in zip(pending.messages, received, strict=True):
                halos[message.d][message.side] = halo
        return tuple((low, high) for low, high in halos)

    def halos(self, W: Tensor, ng: int) -> Halos:
        """Halo exchange without overlap: `begin_halo_exchange` then
        `finish_halo_exchange`.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            State on the block's interior cells, without ghost cells.
        ng : int
            Halo width.

        Returns
        -------
        Halos
        """
        return self.finish_halo_exchange(self.begin_halo_exchange(W, ng))


@dataclass(frozen=True)
class SerialDecomposition(Decomposition):
    """A single process covering the whole domain.

    Periodic directions wrap the block onto itself; every other face is physical. It
    never calls `torch.distributed`.

    Parameters
    ----------
    mesh : Mesh
        The whole domain.
    """

    mesh: Mesh

    def __post_init__(self) -> None:
        _check_whole(self.mesh)

    @property
    def rank(self) -> int:
        """Always 0."""
        return 0

    def neighbor(self, d: int, side: int) -> int | None:
        """0 across a periodic direction, else None."""
        return 0 if self.mesh.periodic[d] else None

    def max(self, x: Tensor) -> Tensor:
        """Largest element of ``x``, a 0-dim tensor."""
        return x.amax()

    def sum(self, x: Tensor) -> Tensor:
        """Sum of the elements of ``x``, a 0-dim tensor."""
        return x.sum()


@dataclass(frozen=True)
class CartesianDecomposition(Decomposition):
    """Cartesian process grid with one block per rank.

    Rank ``r`` sits at grid position ``coords``, with x varying fastest:
    ``coords[d] = (r // prod(dims[:d])) % dims[d]``. Each direction is split into
    `split` blocks, so block sizes differ by at most one cell. Neighbors across a
    periodic direction wrap around the grid.

    Construction does not communicate. The reductions and halo exchanges use the default
    process group that `fvtorch.runtime.Runtime.from_environment` initializes.

    Parameters
    ----------
    runtime : Runtime
        Supplies this process's rank and the number of ranks.
    domain : Mesh
        The whole domain.
    dims : tuple of int
        Ranks per direction, x first. Their product is the number of ranks.
    """

    runtime: Runtime
    domain: Mesh
    dims: tuple[int, ...]

    @classmethod
    def create(cls, runtime: Runtime, domain: Mesh, dims: tuple[int, ...] | None = None) -> Self:
        """Decomposition of ``domain`` over the ranks of ``runtime``.

        Parameters
        ----------
        runtime : Runtime
            Supplies this process's rank and the number of ranks.
        domain : Mesh
            The whole domain.
        dims : tuple of int, optional
            Ranks per direction, x first. Defaults to `process_grid`.
        """
        if dims is None:
            dims = process_grid(runtime.world_size, domain.global_shape)
        return cls(runtime, domain, dims)

    def __post_init__(self) -> None:
        _check_whole(self.domain)
        if len(self.dims) != self.domain.ndim:
            raise ValueError(f"{len(self.dims)} grid sizes for {self.domain.ndim} directions")
        if math.prod(self.dims) != self.runtime.world_size:
            raise ValueError(f"grid {self.dims} does not hold {self.runtime.world_size} ranks")
        if any(not 1 <= p <= n for p, n in zip(self.dims, self.domain.global_shape, strict=True)):
            raise ValueError(f"grid {self.dims} has a direction without a cell for every rank")

    @property
    def rank(self) -> int:
        """Index of this process, from the runtime."""
        return self.runtime.rank

    @property
    def coords(self) -> tuple[int, ...]:
        """Position of this rank in the process grid, x first."""
        return tuple((self.rank // math.prod(self.dims[:d])) % p for d, p in enumerate(self.dims))

    @property
    def mesh(self) -> Mesh:
        """This rank's block of the domain."""
        blocks = [
            split(n, p, c)
            for n, p, c in zip(self.domain.global_shape, self.dims, self.coords, strict=True)
        ]
        return self.domain.block(tuple(s for s, _ in blocks), tuple(n for _, n in blocks))

    def neighbor(self, d: int, side: int) -> int | None:
        """Rank one grid step down (``side=0``) or up (``side=1``) along ``d``, wrapping
        if the direction is periodic, None past a physical face."""
        coords = list(self.coords)
        step = coords[d] + 2 * side - 1
        if not self.domain.periodic[d] and not 0 <= step < self.dims[d]:
            return None
        coords[d] = step % self.dims[d]
        return sum(c * math.prod(self.dims[:e]) for e, c in enumerate(coords))

    def max(self, x: Tensor) -> Tensor:
        """Largest element of ``x`` over all ranks, a 0-dim tensor.

        Gathers every rank's maximum rather than all-reducing with MAX, whose backward in
        `torch.distributed.nn` reduces the gradients with MAX as well. The gradient reaches
        only the elements equal to the global maximum, a subgradient at ties.
        """
        local = x.amax()
        if self.runtime.world_size == 1:
            return local
        return torch.stack(dist_nn.all_gather(local)).amax()

    def sum(self, x: Tensor) -> Tensor:
        """Sum of the elements of ``x`` over all ranks, a 0-dim tensor.

        Its backward pass all-reduces the gradients, so backpropagating the result on
        every rank gives ``world_size`` times the gradient of the global sum.
        """
        local = x.sum()
        if self.runtime.world_size == 1:
            return local
        return dist_nn.all_reduce(local)


def split(n: int, parts: int, index: int) -> tuple[int, int]:
    """Balanced split of ``n`` cells into ``parts`` contiguous blocks.

    The first ``n % parts`` blocks get one extra cell.

    Parameters
    ----------
    n : int
        Number of cells.
    parts : int
        Number of blocks, at most ``n``.
    index : int
        Which block, from 0.

    Returns
    -------
    tuple of int
        ``(start, size)`` of block ``index``.
    """
    if not 1 <= parts <= n:
        raise ValueError(f"cannot split {n} cells into {parts} non-empty blocks")
    if not 0 <= index < parts:
        raise ValueError(f"block {index} out of {parts}")
    base, extra = divmod(n, parts)
    return index * base + min(index, extra), base + (index < extra)


def process_grid(world_size: int, global_shape: Sequence[int]) -> tuple[int, ...]:
    """Process grid that cuts the fewest faces.

    Among the ways to write ``world_size`` as a product of one factor per direction, with
    no more ranks than cells in any direction, picks the one minimizing the number of
    faces between blocks, ``sum_d (dims[d] - 1) * prod_{e != d} N_e``. Ties go to the
    grid with fewer ranks along x.

    Parameters
    ----------
    world_size : int
        Number of ranks.
    global_shape : sequence of int
        Cells per direction in the whole domain, x first.

    Returns
    -------
    tuple of int
        Ranks per direction, x first.
    """
    cells = math.prod(global_shape)

    def cut_faces(dims: tuple[int, ...]) -> int:
        return sum((p - 1) * cells // n for p, n in zip(dims, global_shape, strict=True))

    grids = [
        dims
        for dims in _factorizations(world_size, len(global_shape))
        if all(p <= n for p, n in zip(dims, global_shape, strict=True))
    ]
    if not grids:
        raise ValueError(f"{world_size} ranks do not fit a grid of {tuple(global_shape)} cells")
    return min(grids, key=cut_faces)


def _factorizations(n: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Every ordered way to write ``n`` as a product of ``parts`` positive factors."""
    if parts == 1:
        yield (n,)
        return
    for k in range(1, n + 1):
        if n % k == 0:
            for rest in _factorizations(n // k, parts - 1):
                yield (k, *rest)


def _check_whole(mesh: Mesh) -> None:
    if mesh.start != (0,) * mesh.ndim or mesh.shape != mesh.global_shape:
        raise ValueError("a decomposition starts from a mesh of the whole domain")


def _tag(d: int, receiving_side: int) -> int:
    """Message tag naming the face of the receiving block the slab belongs to."""
    return 2 * d + receiving_side


def _post(
    messages: Sequence[_Message], outgoing: Sequence[Tensor]
) -> tuple[tuple[Tensor, ...], tuple[dist.Work, ...]]:
    """Post one batch exchanging ``outgoing[i]`` with ``messages[i].peer``, receives first.

    The slab received for message ``i`` belongs to face ``(d, side)`` of this block; the
    slab sent lands on face ``(d, 1 - side)`` of the peer. Receives are listed by
    ``(d, side)`` and sends by ``(d, 1 - side)``, i.e. by the face they land on, so the
    messages between two ranks match in order even on backends that ignore tags.
    """
    incoming = tuple(torch.empty_like(t) for t in outgoing)
    if not messages:
        return incoming, ()
    receives = [
        dist.P2POp(dist.irecv, buffer, m.peer, tag=_tag(m.d, m.side))
        for m, buffer in zip(messages, incoming, strict=True)
    ]
    order = sorted(range(len(messages)), key=lambda i: (messages[i].d, 1 - messages[i].side))
    sends = [
        dist.P2POp(
            dist.isend, outgoing[i], messages[i].peer, tag=_tag(messages[i].d, 1 - messages[i].side)
        )
        for i in order
    ]
    return incoming, tuple(dist.batch_isend_irecv(receives + sends))


class _HaloTransfer(torch.autograd.Function):
    """Received halos as functions of the edges sent, so gradients flow back across ranks.

    Inputs are the messages, their requests, the sent edges and the receive buffers;
    outputs are the buffers once the requests complete. The backward pass is the reverse
    exchange: each halo's gradient returns to the rank that sent it.
    """

    @staticmethod
    def forward(
        ctx: Any, messages: tuple[_Message, ...], works: tuple[dist.Work, ...], *tensors: Tensor
    ) -> tuple[Tensor, ...]:
        for work in works:
            work.wait()
        ctx.messages = messages
        return tensors[len(messages) :]

    @staticmethod
    def backward(ctx: Any, *grad_halos: Tensor) -> tuple[Tensor | None, ...]:
        # A halo's gradient goes back across the same face, so the messages are unchanged.
        grad_edges, works = _post(ctx.messages, [g.contiguous() for g in grad_halos])
        for work in works:
            work.wait()
        return None, None, *grad_edges, *(None for _ in grad_halos)
