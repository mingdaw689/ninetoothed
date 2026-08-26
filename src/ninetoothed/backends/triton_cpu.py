"""Triton-CPU backend implementation."""

from typing import TYPE_CHECKING, Any, Mapping

from ninetoothed.backends.core import (
    Artifact,
    Backend,
    Capability,
    Target,
)
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.triton import TARGET_CPU
from ninetoothed.compiler.layout import LayoutTransfer
from ninetoothed.compiler.passes import (
    Context,
    OptimizeSchedule,
    ScheduleCandidate,
)
from ninetoothed.ir import Kernel

if TYPE_CHECKING:
    from ninetoothed.compiler.passes import Registry


class TritonCPUBackend(Backend):
    name = Target.TRITON_CPU
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Triton-CPU backend for CPU execution.",
            "Uses triton_cpu package; syntax identical to GPU triton.",
            "Generated code conditionally imports triton_cpu based on backend tag.",
        ),
    )

    def emit(self, kernel: Kernel) -> Artifact:
        artifact = common.emit(kernel, TARGET_CPU)

        return Artifact(
            backend=Target.TRITON_CPU,
            kernel_name=artifact.kernel_name,
            language=artifact.language,
            sources=artifact.sources,
            entrypoint=artifact.entrypoint,
            metadata=artifact.metadata,
        )


class TritonCPUOptimizeSchedule(OptimizeSchedule):
    name = "ssa.triton_cpu.optimize_schedule"
    supported_backends = (Target.TRITON_CPU,)

    def schedule_candidates(
        self,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
        context: Context,
    ) -> tuple[ScheduleCandidate, ...]:
        if schedule.get("granularity") == "layout-transfer":
            transfer = schedule.get("layout_transfer")

            if not isinstance(transfer, LayoutTransfer) or not transfer.requires_tiling:
                return ()
            return (
                ScheduleCandidate(
                    name="cpu-transpose-32x32",
                    schedule={
                        "tile": {"block_m": 32, "block_n": 32},
                        "num_warps": 1,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "cpu-default"),
                ),
                ScheduleCandidate(
                    name="cpu-transpose-64x64",
                    schedule={
                        "tile": {"block_m": 64, "block_n": 64},
                        "num_warps": 1,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "cpu-throughput"),
                ),
            )

        del analysis, context

        if schedule.get("granularity") != "blocked-linalg":
            return ()
        return (
            ScheduleCandidate(
                name="cpu-balanced",
                schedule={
                    "tile": {"block_m": 64, "block_n": 64, "block_k": 64},
                    "num_warps": 1,  
                    "num_stages": 1,  
                },
                tags=("default", "cpu-optimized"),
            ),
            ScheduleCandidate(
                name="cpu-small",
                schedule={
                    "tile": {"block_m": 32, "block_n": 32, "block_k": 64},
                    "num_warps": 1,
                    "num_stages": 1,
                },
                constraints={"max_m": 256, "max_n": 256, "max_k": 256},
                tags=("small-problem",),
            ),
            ScheduleCandidate(
                name="cpu-large",
                schedule={
                    "tile": {"block_m": 128, "block_n": 128, "block_k": 64},
                    "num_warps": 1,
                    "num_stages": 1,
                },
                tags=("throughput",),
            ),
        )

    def optimization_policy(
        self,
        backend: Target,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        del backend
        granularity = str(schedule.get("granularity", "elementwise-grid"))

        if granularity == "exp-reduction-dot-region":
            return {
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "layout-transfer":
            return {
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "blocked-linalg":
            return {
                "preserve_linalg": False,
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "parallel-reduction":
            return {"schedule": {"num_warps": 1, "num_stages": 1}}

        return {"schedule": {"num_warps": 1, "num_stages": 1}}


def register_ssa_passes(registry: "Registry") -> None:
    from ninetoothed.backends.registry import register_pass_bundle

    register_pass_bundle(
        registry,
        backend=Target.TRITON_CPU,
        optimize_schedule=TritonCPUOptimizeSchedule,
    )
