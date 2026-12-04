# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

FlowType = TypeVar("FlowType")
IteratorType = TypeVar("IteratorType")


@dataclass
class GenericFlowState(Generic[FlowType]):
    live_set: set[FlowType]
    kill_set: set[FlowType]
    gen_set: set[FlowType]

    def __repr__(self) -> str:
        ret_str = ""
        ret_str += "\nliveSet:\n"
        ret_str += str(self.live_set)
        ret_str += "\nkillSet:\n"
        ret_str += str(self.kill_set)
        ret_str += "\ngenSet:\n"
        ret_str += str(self.gen_set)
        return ret_str


# SCHEREMO: Checkout data flow analysis (https://en.wikipedia.org/wiki/Data-flow_analysis)
class GenericFlow(Generic[FlowType, IteratorType]):

    def flow_step(self, live_set: set[FlowType], kill_set: set[FlowType], gen_set: set[FlowType]) -> set[FlowType]:

        # SCHEREMO: Assert general flow invariants
        assert (gen_set & kill_set) == set(
        ), f"ERROR: Spawning and killing {FlowType} instance in same step: \ngenSet = {gen_set}\n killSet = {kill_set}"
        assert (gen_set & live_set) == set(
        ), f"ERROR: Spawning an already live {FlowType} instance : \ngenSet = {gen_set}\n liveSet = {live_set}"
        assert (kill_set - live_set) == set(
        ), f"ERROR: Killing a non-live {FlowType} instance,  \nkillSet = {kill_set}, \nliveSet = {live_set}"

        live_set = (live_set | gen_set) - kill_set

        return live_set

    def flow(self,
             iterator: Iterable[IteratorType],
             initial_live_set: set[FlowType] | None = None) -> list[GenericFlowState[FlowType]]:

        flow_states: list[GenericFlowState[FlowType]] = []

        live_set: set[FlowType] = set()
        if initial_live_set is not None:
            live_set = initial_live_set

        kill_set: set[FlowType]
        gen_set: set[FlowType]

        for step in iterator:

            self.pre_compute_step(step)

            gen_set = self.compute_gen_set(step)
            kill_set = self.compute_kill_set(step)

            flow_states.append(GenericFlowState[FlowType](live_set, kill_set, gen_set))

            live_set = self.flow_step(live_set, kill_set, gen_set)

        flow_states.append(GenericFlowState[FlowType](live_set, set(), set()))

        return flow_states

    def pre_compute_step(self, step: IteratorType) -> None:
        pass

    @abstractmethod
    def compute_gen_set(self, step: IteratorType) -> set[FlowType]:
        pass

    @abstractmethod
    def compute_kill_set(self, step: IteratorType) -> set[FlowType]:
        pass
