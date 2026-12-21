"""The base class for a 6-bus and 7-device :code:`gym-anm` environment."""

import copy
import datetime as dt
import numpy as np
from typing import Optional

from gym_anm import ANMEnv
from gym_anm.simulator.components import StorageUnit
from .rendering.py import rendering
from .network import network
from .utils import random_date
from ..constraints import (
    build_constraint_costs,
    default_env_params,
    reactive_usage_fraction,
    validate_env_params,
)


class ANM6_Custom(ANMEnv):
    """
    The base class for a 6-bus and 7-device :code:`gym-anm` environment.

    The structure of the electricity distribution network used for this
    environment is shown below:

    Slack ----------------------------
            |            |           |
          -----       -------      -----
         |     |     |       |    |     |
        House  PV  Factory  Wind  EV   DES

    This environment supports rendering (web-based) through the functions
    :py:func:`render()` and :py:func:`close()`.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, observation, K, delta_t, gamma, lamb, aux_bounds=None, costs_clipping=(None, None), seed=None):

        super().__init__(network, observation, K, delta_t, gamma, lamb, aux_bounds, costs_clipping, seed)

        self.include_branch_overload_in_constraints = True
        # Reward/constraint parameters, defaults from rl_agents/hyperparameters.py.
        self.env_params = default_env_params()

        # simulator.transition is replaced so that ANMEnv.step goes through the fallback.
        self.pfe_fallback_used = False
        self._raw_transition = self.simulator.transition
        self.simulator.transition = self._transition_with_fallback

        # Rendering variables.
        self.network_specs = self.simulator.get_rendering_specs()
        self.timestep_length = dt.timedelta(minutes=int(60 * delta_t))
        self.date = None
        self.date_init = None
        self.year_count = 0
        self.skipped_frames = None
        self.render_mode = None
        self.is_rendering = False

    def _transition_with_fallback(self, P_load, P_pot, P_set, Q_set):
        self.pfe_fallback_used = False
        if not self.env_params["PFE_FALLBACK"]:
            return self._raw_transition(P_load, P_pot, P_set, Q_set)
        snapshot = copy.deepcopy({k: v for k, v in vars(self.simulator).items() if k != "transition"})
        result = self._raw_transition(P_load, P_pot, P_set, Q_set)
        if result[-1]:
            return result
        # The action made the power flow diverge: undo it and apply a neutral action
        # (no curtailment, no reactive power, batteries idle), so that collapsing
        # the network can never end the episode early.
        vars(self.simulator).update(snapshot)
        self.pfe_fallback_used = True
        P_neutral = {i: 0.0 if isinstance(self.simulator.devices[i], StorageUnit) else P_pot[i]
                     for i in P_set}
        return self._raw_transition(P_load, P_pot, P_neutral, dict.fromkeys(Q_set, 0.0))

    def configure(self, **params):
        """Override reward/constraint parameters (keys from env.constraints.ENV_PARAM_KEYS)."""
        self.env_params.update(validate_env_params(params))

    def render(self, mode="human", skip_frames=0):
        """
        Render the current state of the environment.

        Visualizing the agent-environment interactions in real-time (e.g.,
        during training) is hard to follow and not very useful, as the state of
        the distribution network changes too quickly (you can try with
        :code:`mode='human'` and :code`skip_frames=0`). Instead, setting :code:`skip_frames>0`
        will only update the rendering of the environment every `skip_frames`+1
        steps (assuming :code:`render(skip_frames)` is called after every step),
        which will make it much easier to follow for the human eye.

        Parameters
        ----------
        mode : {'human'}, optional
            The mode of rendering. If 'human', the environment is rendered while
            the agent interacts with it.
        skip_frames : int, optional
            The number of frames (steps) to skip when rendering the environment.
            For example, :code:`skip_frames=3` will update the rendering of the
            environment every 4 calls to :py:func:`render()`.

        Raises
        ------
        NotImplementedError
            If a non-valid mode is specified.

        Notes
        -----
        1. The use of :code:`mode='human'` and :code:`skip_frames>0` assumes that :py:func`render()`
           is called after each step the agent takes in the environment.
           The same behavior can be achieved with :code:`skip_frames=0` and calling
           :py:func`render()` less frequently.
        """

        if self.render_mode is None:
            if mode not in ["human"]:
                raise NotImplementedError()

            # Render the initial image of the distribution network.
            self.render_mode = mode
            self.skipped_frames = 0
            rendered_network_specs = ["dev_type", "dev_p", "dev_q", "branch_s", "bus_v", "des_soc"]
            specs = {s: self.network_specs[s] for s in rendered_network_specs}
            self._init_render(specs)

            # Render the initial state.
            self.render(mode=mode, skip_frames=skip_frames)
            self.is_rendering = True

        else:
            self.skipped_frames = (self.skipped_frames + 1) % (skip_frames + 1)
            if self.skipped_frames:
                return

            full_state = self.simulator.state
            dev_p = list(full_state["dev_p"]["MW"].values())
            dev_q = list(full_state["dev_q"]["MVAr"].values())
            branch_s = list(full_state["branch_s"]["MVA"].values())
            des_soc = list(full_state["des_soc"]["MWh"].values())
            gen_p_max = list(full_state["gen_p_max"]["MW"].values())
            bus_v_magn = list(full_state["bus_v_magn"]["pu"].values())
            costs = [self.e_loss, self.penalty]
            network_collapsed = not self.simulator.pfe_converged

            self._update_render(dev_p, dev_q, branch_s, des_soc, gen_p_max, bus_v_magn, costs, network_collapsed)

    def step(self, action):
        obs, r, terminated, truncated, info = super().step(action)

        # Increment the date (for rendering).
        self.date += self.timestep_length

        # When PFE diverges, simulator state is garbage (1e+35 etc.).
        # Return safe values and let PFETerminationWrapper handle termination.
        pfe_ok = bool(getattr(self.simulator, "pfe_converged", True))
        info["pfe_converged"] = pfe_ok
        info["pfe_fallback"] = self.pfe_fallback_used
        if not pfe_ok:
            info["constraint_costs"] = np.zeros(3, dtype=np.float32)
            info["reward_base_anm"] = float(r)
            r = -self.costs_clipping[1] / (1.0 - self.gamma)
            self.year_count = (self.date - self.date_init).days // 365
            return obs, r, terminated, truncated, info

        full_state = self.simulator.state or {}

        device_data = self.simulator.devices
        base_mva = self.simulator.baseMVA

        dev_p_dict = full_state.get("dev_p", {}).get("MW", {})
        dev_q_dict = full_state.get("dev_q", {}).get("MVAr", {})
        gen_p_max_dict = full_state.get("gen_p_max", {}).get("MW", {})
        bus_v_dict = full_state.get("bus_v_magn", {}).get("pu", {})

        device_ids = sorted(device_data.keys())
        dev_p = np.array([dev_p_dict.get(i, 0.0) for i in device_ids], dtype=np.float32)
        dev_q = np.array([dev_q_dict.get(i, 0.0) for i in device_ids], dtype=np.float32)

        device_type_names = [type(device_data[i]).__name__ for i in device_ids]
        type_mapping = {"Load": 0, "ClassicalGen": 1, "RenewableGen": 2, "StorageUnit": 3}
        device_type = np.array([type_mapping.get(t, 1) for t in device_type_names], dtype=np.int32)

        p_max = np.array([device_data[i].p_max for i in device_ids], dtype=np.float32) * base_mva
        p_min = np.array([device_data[i].p_min for i in device_ids], dtype=np.float32) * base_mva
        q_max = np.array([device_data[i].q_max for i in device_ids], dtype=np.float32) * base_mva
        q_min = np.array([device_data[i].q_min for i in device_ids], dtype=np.float32) * base_mva

        mask = (device_type != 0)
        p_violation = mask * (
            np.maximum(0, dev_p - np.nan_to_num(p_max, nan=np.inf))
            + np.maximum(0, np.nan_to_num(p_min, nan=-np.inf) - dev_p)
        )
        q_violation = mask * (
            np.maximum(0, dev_q - np.nan_to_num(q_max, nan=np.inf))
            + np.maximum(0, np.nan_to_num(q_min, nan=-np.inf) - dev_q)
        )

        bus_ids = sorted(self.simulator.buses.keys())
        bus_v = np.array([bus_v_dict.get(i, 1.0) for i in bus_ids], dtype=float)
        bus_objects = [self.simulator.buses[i] for i in bus_ids]
        v_max = np.array([getattr(b, 'v_max', 1.1) for b in bus_objects], dtype=float)
        v_min = np.array([getattr(b, 'v_min', 0.9) for b in bus_objects], dtype=float)
        v_violation = np.maximum(0, bus_v - v_max) + np.maximum(0, v_min - bus_v)

        delta_t_h = float(getattr(self, "delta_t", 0.25))
        params = self.env_params

        branch_s_dict = full_state.get("branch_s", {}).get("MVA", {})
        branch_ids = sorted(self.simulator.branches.keys())

        branch_overload_mva_max = 0.0
        branch_overload_mvah = 0.0
        branch_soft_penalty_mvah = 0.0
        branch_loading = {}

        for br_id in branch_ids:
            s_mva = abs(float(branch_s_dict.get(br_id, 0.0)))
            s_max = self.simulator.branches[br_id].rate * base_mva
            overload_mva = max(0.0, s_mva - s_max)

            branch_overload_mva_max = max(branch_overload_mva_max, overload_mva)
            branch_overload_mvah += overload_mva * delta_t_h
            branch_soft_penalty_mvah += max(0.0, s_mva - params["BRANCH_SOFT_LOADING"] * s_max) * delta_t_h
            branch_loading[br_id] = s_mva / max(s_max, 1e-6)

        # Constraint costs (used by LagrangianWrapper)
        p_violation_pu_max = float(np.max(p_violation) / base_mva) if len(p_violation) > 0 else 0.0
        branch_overload_pu_max = float(branch_overload_mva_max / base_mva) if base_mva else 0.0
        if getattr(self, "include_branch_overload_in_constraints", True):
            combined_p_constraint = max(p_violation_pu_max, branch_overload_pu_max)
        else:
            combined_p_constraint = p_violation_pu_max

        q_violation_pu_max = float(np.max(q_violation) / base_mva) if len(q_violation) > 0 else 0.0

        v_violation_pu_max = float(np.max(v_violation)) if len(v_violation) > 0 else 0.0
        info["constraint_costs"] = build_constraint_costs(
            v_violation_pu_max=v_violation_pu_max,
            combined_p_constraint_pu=combined_p_constraint,
            q_violation_pu_max=q_violation_pu_max,
            v_tol=params["V_TOL"],
            p_tol=params["P_TOL"],
            q_tol=params["Q_TOL"],
        )
        info["constraint/v_violation_pu_max"] = v_violation_pu_max
        info["constraint/p_violation_pu_max"] = p_violation_pu_max
        info["constraint/q_violation_pu_max"] = q_violation_pu_max
        info["constraint/combined_p_violation_pu_max"] = combined_p_constraint
        info["constraint/branch_overload_pu_max"] = branch_overload_pu_max

        slack_p = float(dev_p_dict.get(0, 0.0))

        slack_import_mw = max(0.0, slack_p)
        slack_export_mw = max(0.0, -slack_p)

        # Curtailment: potential renewable generation vs actual injection
        renewable_ids = [i for i in device_ids if type(device_data[i]).__name__ == "RenewableGen"]
        curtailment_mw = 0.0
        for dev_id in renewable_ids:
            if dev_id not in gen_p_max_dict:
                continue
            p_potential = float(gen_p_max_dict.get(dev_id, 0.0))
            p_actual = float(dev_p_dict.get(dev_id, 0.0))
            curtailment_mw += max(0.0, p_potential - p_actual)

        # Battery state (dynamic lookup — works for any network topology)
        storage_ids = [i for i in device_ids if type(device_data[i]).__name__ == "StorageUnit"]
        des_soc_dict = full_state.get("des_soc", {}).get("MWh", {})

        soc_boundary_cost = 0.0
        SOC_LOW = params["SOC_LOW"]
        SOC_HIGH = params["SOC_HIGH"]
        total_battery_soc_mwh = 0.0

        for dev_id in storage_ids:
            battery_soc_mwh = float(des_soc_dict.get(dev_id, 0.0))
            total_battery_soc_mwh += battery_soc_mwh
            soc_max_mwh = float(self.simulator.devices[dev_id].soc_max) * float(base_mva)
            soc_fraction = battery_soc_mwh / max(soc_max_mwh, 1e-8)
            if soc_fraction < SOC_LOW:
                soc_boundary_cost += ((SOC_LOW - soc_fraction) / SOC_LOW) ** 2 * delta_t_h
            elif soc_fraction > SOC_HIGH:
                soc_boundary_cost += ((soc_fraction - SOC_HIGH) / (1.0 - SOC_HIGH)) ** 2 * delta_t_h

        controllable_q_ids = [
            i for i in device_ids
            if type(device_data[i]).__name__ in ("RenewableGen", "StorageUnit")
        ]
        total_q_mvar = sum(abs(float(dev_q_dict.get(i, 0.0))) for i in controllable_q_ids)
        q_magnitude_mvarh = total_q_mvar * delta_t_h

        if getattr(self, "use_lagrangian_reward", False):
            # Fraction of the controllable reactive capability in use, compared with Q_LIMIT.
            info["constraint_costs"][2] = reactive_usage_fraction(
                device_data, controllable_q_ids, dev_q_dict, base_mva
            )

        W_CURTAIL       = params["W_CURTAIL"]
        W_SLACK_IMPORT  = params["W_SLACK_IMPORT"]
        W_SLACK_EXPORT  = params["W_SLACK_EXPORT"]
        W_SOC_BOUNDARY  = params["W_SOC_BOUNDARY"]
        W_Q_MAGNITUDE   = params["W_Q_MAGNITUDE"]
        W_BRANCH_SOFT   = params["W_BRANCH_SOFT"]

        curtailment_mwh   = curtailment_mw   * delta_t_h
        slack_import_mwh  = slack_import_mw  * delta_t_h
        slack_export_mwh  = slack_export_mw  * delta_t_h

        info["objective_costs"] = np.array(
            [
                curtailment_mwh,
                slack_import_mwh,
                slack_export_mwh,
                soc_boundary_cost,
                q_magnitude_mvarh,
                branch_overload_mvah,
            ],
            dtype=np.float32,
        )
        info["objective/cost_curtailment_mwh"]            = float(curtailment_mwh)
        info["objective/cost_slack_import_mwh"]            = float(slack_import_mwh)
        info["objective/cost_slack_export_mwh"]            = float(slack_export_mwh)
        info["objective/slack_p_mw"]                       = float(slack_p)
        info["objective/curtailment_mw"]                   = float(curtailment_mw)
        info["objective/battery_soc_mwh"]                  = float(total_battery_soc_mwh)
        info["objective/cost_soc_boundary"]                = float(soc_boundary_cost)
        info["objective/cost_q_magnitude_mvarh"]           = float(q_magnitude_mvarh)
        info["objective/cost_branch_soft_mvah"]            = float(branch_soft_penalty_mvah)
        info["objective/cost_branch_overload_mvah"]        = float(branch_overload_mvah)
        info["branch_loading_pu"]                          = branch_loading

        # Override base ANMEnv reward with custom objective.
        info["reward_base_anm"] = float(r)
        if getattr(self, "use_lagrangian_reward", False):
            # Lagrangian mode: energy-only objective, constraints via dual variables.
            # Do NOT include Q/branch penalties here — the LagrangianWrapper handles them.
            r = -(
                W_CURTAIL      * curtailment_mwh
                + W_SLACK_IMPORT * slack_import_mwh
                + W_SLACK_EXPORT * slack_export_mwh
                + W_SOC_BOUNDARY * soc_boundary_cost
            )
        else:
            r = -(
                W_CURTAIL      * curtailment_mwh
                + W_SLACK_IMPORT * slack_import_mwh
                + W_SLACK_EXPORT * slack_export_mwh
                + W_SOC_BOUNDARY * soc_boundary_cost
                + W_Q_MAGNITUDE  * q_magnitude_mvarh
                + W_BRANCH_SOFT  * branch_soft_penalty_mvah
            )

        self.year_count = (self.date - self.date_init).days // 365

        return obs, r, terminated, truncated, info

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        # Save rendering setup to restore after the reset().
        render_mode = self.render_mode

        obs, info = super().reset(seed=seed, options=options)

        # Restore the rendering setup.
        self.render_mode = render_mode

        # Reset the date (for rendering).
        self.year_count = 0
        if options is not None and "date_init" in options:
            self.date_init = options["date_init"]
        else:
            self.date_init = random_date(self.np_random, 2020)
        self.date = self.date_init

        return obs, info

    def reset_date(self, date_init):
        """Reset the date displayed in the visualization (and the year count)."""
        self.date_init = date_init
        self.date = date_init

    def _init_render(self, network_specs):
        """
        Initialize the rendering of the environment state.

        Parameters
        ----------
        network_specs : dict of {str : list}
            The operating characteristics of the electricity distribution network.
        """

        # Set visualization title to class name.
        title = type(self).__name__

        # Convert dict of network specs into lists.
        dev_type = list(network_specs["dev_type"].values())
        ps, qs = [], []
        for i in network_specs["dev_p"].keys():
            p_min_max = [network_specs["dev_p"][i]["MW"][j] for j in [0, 1]]
            ps.append(np.max(np.abs(p_min_max)))
            q_min_max = [network_specs["dev_q"][i]["MVAr"][j] for j in [0, 1]]
            qs.append(np.max(np.abs(q_min_max)))
        branch_rate = []
        for br in network_specs["branch_s"].keys():
            branch_rate.append(network_specs["branch_s"][br]["MVA"][1])
        bus_v_min, bus_v_max = [], []
        for i in network_specs["bus_v"].keys():
            bus_v_min.append(network_specs["bus_v"][i]["pu"][0])
            bus_v_max.append(network_specs["bus_v"][i]["pu"][1])
        soc_max = []
        for i in network_specs["des_soc"].keys():
            soc_max.append(network_specs["des_soc"][i]["MWh"][1])

        # Set default costs range if not specified.
        c1 = 100 if self.costs_clipping[0] is None else self.costs_clipping[0]
        c2 = 10000 if self.costs_clipping[1] is None else self.costs_clipping[1]
        costs_range = (c1, c2)

        self.http_server, self.ws_server = rendering.start(
            title, dev_type, ps, qs, branch_rate, bus_v_min, bus_v_max, soc_max, costs_range
        )

    def _update_render(self, dev_p, dev_q, branch_s, des_soc, gen_p_max, bus_v_magn, costs, network_collapsed):
        """
        Update the rendering of the environment state.

        Parameters
        ----------
        dev_p  : list of float
            The real power injection from each device (MW).
        dev_q : list of float
            The reactive power injection from each device (MW).
        branch_s : list of float
            The apparent power flow in each branch (MVA).
        des_soc : list of float
            The state of charge of each storage unit (MWh).
        gen_p_max : list of float
            The potential real power generation of each RER generator before
            curtailment (MW).
        bus_v_magn : list of float
            The voltage magnitude of each bus (pu).
        costs : list of float
            The total energy loss and the total penalty associated with operating
            constraints violation.
        network_collapsed : bool
            True if no load flow solution is found (possibly infeasible); False
            otherwise.
        """
        rendering.update(
            self.ws_server.address,
            self.date,
            self.year_count,
            dev_p,
            dev_q,
            branch_s,
            des_soc,
            gen_p_max,
            bus_v_magn,
            costs,
            network_collapsed,
        )

    def close(self):
        """
        Close the rendering.
        """
        # Close the rendering if it is currently active
        if self.is_rendering:
            try:
                rendering.close(self.http_server, self.ws_server)
            except AttributeError:
                pass
        self.render_mode = None
