"""The safety supervisor. Every phase change at junction C goes through here.

A controller, learned or otherwise, returns an ActionRequest. This module decides
what the signal actually does. The separation matters because a controller's output
is not something you can bound in advance, while this module's output is a walk over
an explicit transition table that contains no illegal transition to begin with.

What this module enforces, in priority order:

  1. Minimum green, maximum green, and a full yellow plus red clearance on every
     switch. These are never shortened, by anything, including an ambulance.
  2. Emergency vehicle preemption. A request, served at the next safe opportunity.
  3. A fairness floor. An approach that has waited too long is served next.
  4. Transit signal priority, conditioned on the bus being behind schedule.
  5. The controller's request, if nothing above has already decided.

And two fallbacks, because the controller or its inputs can fail:

  * Invalid controller output, detectors healthy, falls back to a gap-based rule.
  * Stale detector data falls back to the fixed-time plan, because gap-based control
    needs the very data that just failed.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import phases
from config import (
    BUS_LATENESS_THRESHOLD_SECONDS,
    FAIRNESS_THRESHOLD_SECONDS,
    GROUP_OF_APPROACH,
    APPROACHES_OF_GROUP,
    other_group,
)
from observation import ActionRequest, ExecutedAction, Observation

# The control interval. A decision taken now takes effect for the next simulated
# second, so a controller must be shown the elapsed time its decision will produce,
# not the time already elapsed. Build observations with
# `supervisor.elapsed + DEFAULT_DT`. Showing the pre-increment value makes every
# green one second longer than the controller asked for, which lengthened the cycle
# from 72 s to 74 s and cost 24 percent more delay on a near-saturated approach.
DEFAULT_DT = 1.0

GREEN_PHASES = ("ns_green", "ew_green", "ew_green_walk", "ew_green_ped_clear")
# Green phases where a controller actually has a say. The walk interval is a fixed
# sub-phase that ends on time, so nothing is asked of the controller during it.
DECISION_PHASES = ("ns_green", "ew_green", "ew_green_ped_clear")
INTERPHASES = ("ns_yellow", "all_red_1", "ew_yellow", "all_red_2")

# The green a fixed-time fallback serves. Matches the fixed program in the network.
FALLBACK_FIXED_GREEN = 30.0

MODE_NORMAL = "normal"
MODE_FALLBACK_ACTUATED = "fallback_actuated"
MODE_FALLBACK_FIXED = "fallback_fixed"


def group_of_phase(phase_name):
    if phase_name.startswith("ns"):
        return "ns"
    if phase_name.startswith("ew"):
        return "ew"
    return None


class SafetySupervisor:
    def __init__(self, start_phase="ns_green", fairness_enabled=True):
        if start_phase not in phases.PHASE_STATE:
            raise ValueError("unknown phase %r" % start_phase)
        # The fairness floor is a control policy, not a safety rule. Measurements at
        # M4 showed it changes delay by up to 46 percent on its own, so it has to be
        # switchable to be attributable. Safety rules have no such switch.
        self.fairness_enabled = fairness_enabled
        self.phase = start_phase
        self.elapsed = 0.0
        # Time the current group has been green across all of its green phases, so
        # the walk interval and the clearance interval both count toward max green.
        self.group_green_elapsed = 0.0
        self.mode = MODE_NORMAL
        self.events = []
        self.override_count = 0
        self.decision_count = 0
        self.fallback_activations = 0
        self._was_falling_back = False

    # -- helpers ---------------------------------------------------------------

    def _advance(self, successor, now, reason):
        self.events.append((now, self.phase, successor, reason))
        self.phase = successor
        self.elapsed = 0.0
        if successor in GREEN_PHASES:
            if group_of_phase(successor) != group_of_phase(self.events[-1][1]):
                self.group_green_elapsed = 0.0
        else:
            self.group_green_elapsed = 0.0

    def _next_after_all_red(self, obs, preempting):
        """Entering the east-west group, decide whether to serve the walk interval.

        The walk interval is served when a pedestrian is waiting. It is skipped when
        entering preemption, which the MUTCD permits for pedestrian intervals even
        though it never permits shortening a vehicle clearance interval."""
        if self.phase == "all_red_1":
            if obs.ped_request and not preempting:
                return "ew_green_walk"
            return "ew_green"
        return "ns_green"

    def _determine_mode(self, obs, request):
        if not obs.sensors_healthy:
            return MODE_FALLBACK_FIXED
        if not isinstance(request, ActionRequest):
            return MODE_FALLBACK_ACTUATED
        return MODE_NORMAL

    def _gap_based_decision(self, obs, group):
        """The actuated fallback. Hold while vehicles are still arriving on the
        green approaches, give up the green when they are not."""
        queue = sum(obs.queues.get(a, 0) for a in APPROACHES_OF_GROUP[group])
        return ActionRequest.HOLD if queue > 0 else ActionRequest.REQUEST_SWITCH

    # -- the decision ----------------------------------------------------------

    def step(self, obs: Observation, request, dt: float = 1.0) -> ExecutedAction:
        self.elapsed += dt
        if self.phase in GREEN_PHASES:
            self.group_green_elapsed += dt

        mode = self._determine_mode(obs, request)
        if mode != MODE_NORMAL and not self._was_falling_back:
            self.fallback_activations += 1
        self._was_falling_back = mode != MODE_NORMAL
        self.mode = mode

        raw_request = request if isinstance(request, ActionRequest) else None
        preempting = obs.emergency is not None

        # An interphase runs its full length. Nothing shortens it.
        if self.phase in INTERPHASES:
            duration = phases.PHASE_MIN_DURATION[self.phase]
            if self.elapsed >= duration:
                successors = phases.TRANSITIONS[self.phase]
                successor = (self._next_after_all_red(obs, preempting)
                             if len(successors) > 1 else successors[0])
                self._advance(successor, obs.time, "interphase complete")
            return self._result(raw_request, ActionRequest.HOLD,
                                "clearance interval, cannot be shortened", mode,
                                counts=False)

        # The walk interval is a fixed sub-phase. It ends on time, then the
        # pedestrian clearance begins.
        if self.phase == "ew_green_walk":
            if self.elapsed >= phases.WALK:
                self._advance("ew_green_ped_clear", obs.time, "walk interval complete")
            return self._result(raw_request, ActionRequest.HOLD,
                                "pedestrian walk interval", mode, counts=False)

        self.decision_count += 1
        group = group_of_phase(self.phase)
        minimum = phases.PHASE_MIN_DURATION[self.phase]

        decision, reason = self._decide(obs, raw_request, group, minimum, mode)

        if decision is ActionRequest.REQUEST_SWITCH:
            self._advance(phases.TRANSITIONS[self.phase][0], obs.time, reason)

        return self._result(raw_request, decision, reason, mode)

    def _decide(self, obs, raw_request, group, minimum, mode):
        """Returns the action and the reason. This is the whole policy, in order."""
        forced = self.priority_decision(obs, group, minimum, mode,
                                        self.elapsed, self.group_green_elapsed)
        if forced is not None:
            return forced

        if mode == MODE_FALLBACK_FIXED:
            if self.group_green_elapsed >= FALLBACK_FIXED_GREEN:
                return ActionRequest.REQUEST_SWITCH, "fallback to fixed plan, green complete"
            return ActionRequest.HOLD, "fallback to fixed plan, detectors stale"

        if mode == MODE_FALLBACK_ACTUATED:
            decision = self._gap_based_decision(obs, group)
            return decision, "fallback to gap-based rule, controller output invalid"

        if raw_request is ActionRequest.REQUEST_SWITCH:
            return ActionRequest.REQUEST_SWITCH, "controller requested switch"
        return ActionRequest.HOLD, "controller holding"

    def priority_decision(self, obs, group, minimum, mode, elapsed, group_green_elapsed):
        """Every rule that outranks the controller. Returns (action, reason) when one
        of them decides, and None when the controller's request will be honoured.

        The learning environment calls this to find the moments where the agent is
        actually in control. Training on a transition whose action the supervisor
        overrode would teach the agent from a decision it never made."""
        opposite = other_group(group)

        # 1. Minimum green. Nothing overrides it, including an ambulance.
        if elapsed < minimum:
            if self.phase == "ew_green_ped_clear":
                return ActionRequest.HOLD, "pedestrian clearance interval, %.0fs of %.0fs" % (
                    elapsed, minimum)
            return ActionRequest.HOLD, "minimum green, %.0fs of %.0fs" % (elapsed, minimum)

        # 2. Emergency vehicle. A request served at the next safe opportunity, which
        #    is now, because minimum green has just been satisfied.
        if obs.emergency is not None:
            ev_group = GROUP_OF_APPROACH.get(obs.emergency.approach)
            if ev_group == group:
                return ActionRequest.HOLD, "emergency hold for %s on %s" % (
                    obs.emergency.vehicle_id, obs.emergency.approach)
            return ActionRequest.REQUEST_SWITCH, "emergency preemption for %s on %s" % (
                obs.emergency.vehicle_id, obs.emergency.approach)

        # 3. Maximum green. Applies to the group's whole green, walk interval included.
        if group_green_elapsed >= phases.MAX_GREEN:
            return ActionRequest.REQUEST_SWITCH, "maximum green reached at %.0fs" % group_green_elapsed

        # 4. Fairness floor. Skipped when the detectors are stale, because the waits
        #    would be stale too. The fixed fallback serves both groups every cycle,
        #    which is the fairness guarantee in that mode.
        if self.fairness_enabled and mode != MODE_FALLBACK_FIXED:
            for approach in APPROACHES_OF_GROUP[opposite]:
                waited = obs.waits.get(approach, 0.0)
                if waited >= FAIRNESS_THRESHOLD_SECONDS:
                    return ActionRequest.REQUEST_SWITCH, "fairness floor, %s waited %.0fs" % (
                        approach, waited)

        # 5. Transit priority, conditioned on lateness. The request may be denied,
        #    and it never skips a clearance interval or a pedestrian interval.
        if obs.bus is not None and obs.bus.lateness_seconds >= BUS_LATENESS_THRESHOLD_SECONDS:
            bus_group = GROUP_OF_APPROACH.get(obs.bus.approach)
            if bus_group == group:
                return ActionRequest.HOLD, "bus priority, extending green for %s, %.0fs late" % (
                    obs.bus.vehicle_id, obs.bus.lateness_seconds)
            return ActionRequest.REQUEST_SWITCH, "bus priority, early green for %s, %.0fs late" % (
                obs.bus.vehicle_id, obs.bus.lateness_seconds)

        # Nothing above decided, so the controller's request stands.
        return None

    def _result(self, raw_request, executed, reason, mode, counts=True):
        overridden = raw_request is not None and raw_request is not executed
        # Only count an override where a decision was also counted. During an
        # interphase the controller is not being asked anything, so a request that
        # goes unheeded there is not an override of a decision. Counting it made the
        # reported rate exceed 100 percent for a controller that asks on every step.
        if overridden and counts:
            self.override_count += 1
        return ExecutedAction(
            requested=raw_request if raw_request is not None else ActionRequest.HOLD,
            executed=executed,
            reason=reason,
            overridden=overridden,
            phase_name=self.phase,
            state=phases.PHASE_STATE[self.phase],
            mode=mode,
        )

    def will_honour_controller(self, obs, dt=DEFAULT_DT):
        """True when the controller's next request will be carried out as asked.

        Evaluates the rules against the timers as they WILL be after the next step,
        not as they are now. Checking the current values marks a phase one second
        below maximum green as a free choice, and the request is then overridden.
        The learning environment uses this to find the moments the agent controls."""
        if self.phase not in DECISION_PHASES:
            return False
        group = group_of_phase(self.phase)
        minimum = phases.PHASE_MIN_DURATION[self.phase]
        mode = self._determine_mode(obs, ActionRequest.HOLD)
        if mode != MODE_NORMAL:
            return False
        forced = self.priority_decision(obs, group, minimum, mode,
                                        self.elapsed + dt, self.group_green_elapsed + dt)
        return forced is None

    @property
    def decision_elapsed(self):
        """The elapsed time the next decision will produce. Observations must carry
        this, not `elapsed`. See DEFAULT_DT."""
        return self.elapsed + DEFAULT_DT

    @property
    def override_rate(self):
        """The share of decisions the supervisor changed. Report this beside every
        result. A policy overridden most of the time is not producing the result."""
        if self.decision_count == 0:
            return 0.0
        return self.override_count / float(self.decision_count)
