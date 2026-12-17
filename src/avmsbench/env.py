"""GPU-batched POMDP environment: autonomous EV fleet as mobile storage for critical loads.

One decision step = cfg.dt_min physical minutes (default 5 x 1 min), T = 24 decision steps.
Actions per vehicle slot: destination in {AP0..AP4, STAY, DEPOT} and discharge level {0, 1/2, 1}.
Vehicles in transit ignore actions (mask).  Unit power factor, active power only.
"""
from __future__ import annotations

import torch

from .config import DEST_DEPOT, DEST_STAY, N_DEST, EnvConfig
from .road import INF
from .world import World

VEH_F = 23
BUS_F = 6
LINK_F = 5
GLOB_F = 4


class VecEnv:
    def __init__(self, world: World, cfg: EnvConfig | None = None):
        self.w = world
        self.cfg = cfg or world.cfg
        self.dev = world.device
        self.V = self.cfg.max_veh
        self.nb = world.gd.n_bus
        self.m = world.rd.n_link
        self.nn = world.rd.n_node
        self.n_fac = len(self.cfg.fac_bus)
        self.n_ap = len(self.cfg.ap_bus)
        self.obs_dim = self.V * VEH_F + self.nb * BUS_F + self.m * LINK_F + GLOB_F

    # ------------------------------------------------------------------ reset
    def reset(self, scen: dict):
        c, w, dev = self.cfg, self.w, self.dev
        s = {k: v.to(dev) for k, v in scen.items()}
        self.s = s
        B = s["n_veh"].shape[0]
        self.B = B
        V = self.V
        ar = torch.arange(V, device=dev)
        self.present = ar.unsqueeze(0) < s["n_veh"].unsqueeze(1)
        self.node = s["veh_node0"].clone()
        self.link = torch.full((B, V), -1, dtype=torch.long, device=dev)
        self.rem = torch.zeros(B, V, device=dev)
        self.link_tt0 = torch.ones(B, V, device=dev)
        self.target = self.node.clone()
        self.transit = torch.zeros(B, V, dtype=torch.bool, device=dev)
        self.at_ap = torch.full((B, V), -1, dtype=torch.long, device=dev)
        self.conn_ready = torch.full((B, V), 1e9, device=dev)
        self.soc = s["soc0"].clone() * self.present
        self.level = torch.zeros(B, V, dtype=torch.long, device=dev)
        self.cmd_dest = torch.full((B, V), DEST_STAY, dtype=torch.long, device=dev)
        self.cmd_step = torch.full((B, V), -99, dtype=torch.long, device=dev)   # step of last move command
        self.fault = s["line_fault"].clone()
        self.t = 0
        self.minute = 0
        # settings that may be overridden per evaluation
        self.dispatch_delay = c.dispatch_delay_min
        self.drop_p = s["drop_p"] if c.comm_on else torch.zeros_like(s["drop_p"])
        self.delay = s["delay"] if c.comm_on else torch.zeros_like(s["delay"])
        unusable = s["link_closed"].clone()
        if c.odd_on:
            unusable |= s["odd_closed"]
        self.unusable = unusable
        self.bpr_tt = w.road.bpr(s["demand_mult"]) * c.tt_mult
        if "tt_mult" in s:
            self.bpr_tt = self.bpr_tt * s["tt_mult"].unsqueeze(1)
        self.crit_kw = w.fac_kw.unsqueeze(0) * s["crit_mult"]
        self.load_p = w.grid.p_kw.unsqueeze(0) * s["load_factor"].unsqueeze(1)
        self.load_q = w.grid.q_kvar.unsqueeze(0) * s["load_factor"].unsqueeze(1)
        self._update_topology()
        self._update_roads()
        self.u = torch.ones(B, self.nb, device=dev)
        self.connected = torch.zeros(B, V, dtype=torch.bool, device=dev)
        self.last_draw = torch.zeros(B, V, device=dev)
        self.last_served = torch.zeros(B, self.n_fac, device=dev)
        # episode accumulators
        self.ens = torch.zeros(B, self.n_fac, device=dev)
        self.first_supply = torch.full((B, self.n_fac), float("nan"), device=dev)
        self.served_curve = torch.zeros(B, c.T, device=dev)       # fraction of out critical demand served
        self.n_low_total = torch.zeros(B, device=dev)
        self.viol_total = torch.zeros(B, device=dev)
        self.energy_drawn = torch.zeros(B, device=dev)
        self.energy_served = torch.zeros(B, device=dev)
        self.energy_drive = torch.zeros(B, device=dev)
        self.energy_export = torch.zeros(B, device=dev)
        # telemetry memory
        self.hist = []      # list of true snapshots by step
        self._init_mem()
        self._snapshot_and_receive()
        return self.obs()

    # --------------------------------------------------------------- topology
    def _update_topology(self):
        self.root = self.w.grid.component_root(self.fault)
        self.bus_out = self.root != 0
        self.fac_out = self.bus_out[:, self.w.fac_bus]

    def _update_roads(self):
        c, w = self.cfg, self.w
        tt = self.bpr_tt.clone()
        if c.dark_on:
            node_dark = self.bus_out.gather(1, w.node_bus.unsqueeze(0).expand(self.B, -1))
            self.link_dark = node_dark[:, w.road.src] | node_dark[:, w.road.dst]
            tt = torch.where(self.link_dark, tt * c.dark_mult, tt)
        else:
            self.link_dark = torch.zeros_like(self.unusable)
        self.tt = tt
        tt_use = torch.where(self.unusable, torch.full_like(tt, INF), tt)
        self.dist, self.nxt = w.road.shortest(tt_use)

    # ----------------------------------------------------------------- masks
    def can_act(self):
        """[B, V] bool: vehicle present and not in transit (actions otherwise ignored)."""
        return self.present & ~self.transit

    # ------------------------------------------------------------------ step
    def step(self, dest: torch.Tensor, level: torch.Tensor):
        c, w = self.cfg, self.w
        B, V = self.B, self.V
        act = self.can_act()
        dest = dest.to(self.dev).long()
        level = level.to(self.dev).long()
        # --- apply commands
        is_stay = dest == DEST_STAY
        tgt = torch.where(dest == DEST_DEPOT, torch.full_like(dest, w.depot),
                          w.ap_node[dest.clamp(max=self.n_ap - 1)])
        tgt = torch.where(is_stay, self.node, tgt)
        same_ap_connected = (dest < self.n_ap) & (self.at_ap == dest)
        new_move = act & ~is_stay & ~same_ap_connected
        self.cmd_dest = torch.where(act, dest, self.cmd_dest)
        self.level = torch.where(act, level, self.level)
        self.target = torch.where(new_move, tgt, self.target)
        self.cmd_step = torch.where(new_move, torch.full_like(self.cmd_step, self.t), self.cmd_step)
        self.transit = self.transit | new_move
        self.at_ap = torch.where(new_move, torch.full_like(self.at_ap, -1), self.at_ap)
        self.conn_ready = torch.where(new_move, torch.full_like(self.conn_ready, 1e9), self.conn_ready)

        ens_step = torch.zeros(B, self.n_fac, device=self.dev)
        viol_step = torch.zeros(B, device=self.dev)
        served_frac_acc = torch.zeros(B, device=self.dev)
        served_kw_acc = torch.zeros(B, self.n_fac, device=self.dev)
        for i in range(c.dt_min):
            self._move_minute()
            e, v, sf = self._power_minute()
            ens_step += e
            viol_step += v
            served_frac_acc += sf
            served_kw_acc += self.last_served
            self.minute += 1
            # repairs
            rep = self.fault & (self.s["repair"] <= self.minute)
            if rep.any():
                self.fault = self.fault & ~rep
                self._update_topology()
        self._update_roads()
        at_depot = (self.node == w.depot) & (self.link < 0)
        n_low = (self.present & (self.soc < c.soc_low) & ~at_depot).float().sum(1)
        self.served_curve[:, self.t] = served_frac_acc / c.dt_min
        self.ens += ens_step
        self.n_low_total += n_low
        self.viol_total += viol_step
        wens = (ens_step * w.fac_w).sum(1)
        reward = -wens - c.lam_soc * n_low - c.lam_v * viol_step
        self.t += 1
        self._snapshot_and_receive()
        done = self.t >= c.T
        info = {"ens": ens_step, "wens": wens, "n_low": n_low, "viol": viol_step,
                "served_kw": served_kw_acc / c.dt_min}
        return self.obs(), reward, done, info

    def _enter_links(self, mask, carry):
        """Vehicles in `mask` at a node choose next hop towards target and enter that link."""
        w, c = self.w, self.cfg
        bi = torch.arange(self.B, device=self.dev).unsqueeze(1).expand(-1, self.V)
        nh = self.nxt[bi, self.node, self.target]
        stuck = mask & (nh < 0)
        go = mask & (nh >= 0)
        lid = w.road.link_id[self.node, nh.clamp(min=0)]
        lid = torch.where(go, lid, torch.full_like(lid, -1))
        tt = self.tt.gather(1, lid.clamp(min=0))
        stall = torch.zeros_like(tt)
        if c.dark_on:
            dark = self.link_dark.gather(1, lid.clamp(min=0))
            m = min(self.minute, self.s["u_stall"].shape[1] - 1)
            stall = (dark & (self.s["u_stall"][:, m, :] < c.stall_p)).float() * c.stall_min
        self.link = torch.where(go, lid, self.link)
        self.rem = torch.where(go, tt + stall + carry, self.rem)
        self.link_tt0 = torch.where(go, tt + stall, self.link_tt0)
        self.transit = self.transit & ~stuck

    def _arrive(self, mask):
        w = self.w
        self.transit = self.transit & ~mask
        ap = w.node_ap[self.node]
        to_ap = mask & (ap >= 0)
        self.at_ap = torch.where(to_ap, ap, self.at_ap)
        self.conn_ready = torch.where(to_ap, torch.full_like(self.conn_ready, float(self.minute + self.cfg.connect_min)),
                                      self.conn_ready)

    def _move_minute(self):
        c = self.cfg
        if self.minute < self.dispatch_delay:
            return
        zero = torch.zeros_like(self.rem)
        # A: vehicles waiting at a node with a pending trip
        at_node = self.transit & (self.link < 0)
        reached = at_node & (self.node == self.target)
        self._arrive(reached)
        self._enter_links(at_node & ~reached, zero)
        # B: move along links
        on_link = self.transit & (self.link >= 0)
        self.rem = torch.where(on_link, self.rem - 1.0, self.rem)
        de = on_link.float() * c.drive_kw / 60.0
        self.soc = (self.soc - de / c.batt_kwh).clamp(min=0.0)
        self.energy_drive += de.sum(1)
        # C: arrivals at nodes
        hit = on_link & (self.rem <= 1e-6)
        carry = torch.where(hit, self.rem, zero)
        self.node = torch.where(hit, self.w.road.dst[self.link.clamp(min=0)], self.node)
        self.link = torch.where(hit, torch.full_like(self.link, -1), self.link)
        reached = hit & (self.node == self.target)
        self._arrive(reached)
        self._enter_links(hit & ~reached, carry)

    def _power_minute(self):
        c, w = self.cfg, self.w
        B = self.B
        conn = self.present & (self.at_ap >= 0) & ~self.transit & (self.minute >= self.conn_ready)
        self.connected = conn
        p_avail = ((self.soc - c.soc_floor).clamp(min=0) * c.batt_kwh * 60.0)
        setp = torch.minimum(self.level.float() / 2.0 * c.pmax_kw, p_avail) * conn
        apidx = self.at_ap.clamp(min=0)
        S_ap = torch.zeros(B, self.n_ap, device=self.dev).scatter_add_(1, apidx, setp)
        rootAP = self.root[:, w.ap_bus]                  # [B, A]
        rootF = self.root[:, w.fac_bus]                  # [B, K]
        fout = self.fac_out
        D = self.crit_kw * fout
        same_FA = (rootF.unsqueeze(2) == rootAP.unsqueeze(1)) & fout.unsqueeze(2)   # [B,K,A]
        isl_sup = (same_FA.float() * S_ap.unsqueeze(1)).sum(2)                      # [B,K]
        served = torch.zeros_like(D)
        order = sorted(range(self.n_fac), key=lambda k: -c.fac_weight[k])
        for idx, k in enumerate(order):
            used = torch.zeros(B, device=self.dev)
            for j in order[:idx]:
                used += served[:, j] * (rootF[:, j] == rootF[:, k]).float()
            served[:, k] = torch.minimum(D[:, k], (isl_sup[:, k] - used).clamp(min=0)) * fout[:, k]
        # draw fractions per AP
        same_AA = (rootAP.unsqueeze(2) == rootAP.unsqueeze(1)).float()               # [B,A,A]
        isl_S = (same_AA * S_ap.unsqueeze(1)).sum(2)                                 # [B,A]
        same_AF = (rootAP.unsqueeze(2) == rootF.unsqueeze(1)) & fout.unsqueeze(1)   # [B,A,K]
        isl_served = (same_AF.float() * served.unsqueeze(1)).sum(2)
        frac = torch.where(isl_S > 1e-9, isl_served / isl_S.clamp(min=1e-9), torch.zeros_like(isl_S))
        energized_ap = rootAP == 0
        frac = torch.where(energized_ap, torch.ones_like(frac), frac).clamp(0, 1)
        draw = setp * frac.gather(1, apidx) * conn
        self.soc = (self.soc - draw / 60.0 / c.batt_kwh).clamp(min=0.0)
        export = (draw * energized_ap.gather(1, apidx).float()).sum(1)
        self.energy_drawn += draw.sum(1) / 60.0
        self.energy_export += export / 60.0
        self.energy_served += served.sum(1) / 60.0
        self.last_draw = draw
        # first supply time
        fs = (served > 1e-6) & torch.isnan(self.first_supply)
        self.first_supply = torch.where(fs, torch.full_like(self.first_supply, float(self.minute)), self.first_supply)
        ens = (D - served) / 60.0
        dem_out = D.sum(1)
        sf = torch.where(dem_out > 0, served.sum(1) / dem_out.clamp(min=1e-9), torch.ones_like(dem_out))
        # voltages (LinDistFlow)
        en = ~self.bus_out
        p_net = self.load_p * en
        q_net = self.load_q * en
        inj_bus = torch.zeros(B, self.nb, device=self.dev).scatter_add_(1, w.ap_bus[apidx], draw)
        p_net = p_net - inj_bus
        p_net = p_net.scatter_add(1, w.fac_bus.unsqueeze(0).expand(B, -1), served)
        u = w.grid.voltages(self.root, p_net, q_net)
        self.u = u
        self.last_p_net = p_net
        self.last_root = self.root
        self.last_fault = self.fault.clone()
        self.last_q_net = q_net
        self.last_served = served
        viol = ((c.v_min ** 2 - u).clamp(min=0) + (u - c.v_max ** 2).clamp(min=0)).sum(1)
        return ens, viol, sf

    # ------------------------------------------------------------ telemetry
    def _init_mem(self):
        B, V, dev = self.B, self.V, self.dev
        self.mem_veh = torch.zeros(B, V, 11, device=dev)       # x,y,soc,conn,ap5,depot,discharge
        self.mem_veh_age = torch.full((B, V), 99.0, device=dev)
        self.mem_veh_fresh = torch.zeros(B, V, device=dev)
        self.mem_veh_node = torch.full((B, V), self.w.depot, dtype=torch.long, device=dev)  # last reported node
        self.mem_veh_soc = torch.zeros(B, V, device=dev)
        self.mem_veh_step = torch.full((B, V), -99, dtype=torch.long, device=dev)  # step the report was generated
        self.mem_veh_ever = torch.zeros(B, V, dtype=torch.bool, device=dev)
        self.mem_bus = torch.zeros(B, self.nb, 3, device=dev)  # energized, voltage, facility served frac
        self.mem_bus_age = torch.full((B, self.nb), 99.0, device=dev)
        self.mem_bus_fresh = torch.zeros(B, self.nb, device=dev)
        self.mem_bus_ever = torch.zeros(B, self.nb, dtype=torch.bool, device=dev)
        self.mem_link = torch.zeros(B, self.m, device=dev)     # speed ratio fftt/tt (0 = blocked)
        self.mem_link_age = torch.full((B, self.m), 99.0, device=dev)
        self.mem_link_fresh = torch.zeros(B, self.m, device=dev)
        self.mem_link_ever = torch.zeros(B, self.m, dtype=torch.bool, device=dev)

    def _true_snapshot(self):
        w, c = self.w, self.cfg
        xy0 = w.node_xy[self.node]
        on = self.link >= 0
        lk = self.link.clamp(min=0)
        xy1 = w.node_xy[w.road.dst[lk]]
        prog = (1 - self.rem / self.link_tt0.clamp(min=1e-6)).clamp(0, 1).unsqueeze(-1)
        xy = torch.where(on.unsqueeze(-1), xy0 + (xy1 - xy0) * prog, xy0)
        conn = (self.present & (self.at_ap >= 0) & ~self.transit & (self.minute >= self.conn_ready)).float()
        ap1h = torch.nn.functional.one_hot(self.at_ap.clamp(min=0), self.n_ap).float() * (self.at_ap >= 0).unsqueeze(-1)
        depot = ((self.node == w.depot) & ~on).float()
        dis = (self.last_draw / c.pmax_kw).unsqueeze(-1)            # own discharge power (vehicle telemetry)
        veh = torch.cat([xy, self.soc.unsqueeze(-1), conn.unsqueeze(-1), ap1h, depot.unsqueeze(-1), dis], -1)
        en = (~self.bus_out).float()
        served = torch.zeros(self.B, self.nb, device=self.dev)
        served[:, w.fac_bus] = self.last_served / w.fac_kw          # facility meter: served critical power
        bus = torch.stack([en, self.u.clamp(min=0).sqrt() * en, served], -1)
        spd = w.road.fftt.unsqueeze(0) / self.tt
        spd = torch.where(self.s["link_closed"], torch.zeros_like(spd), spd)
        node_rep = torch.where(on, w.road.src[lk], self.node)
        if c.soc_obs_bias != 0.0:
            veh[..., 2] = (veh[..., 2] + c.soc_obs_bias).clamp(0, 1)
        return dict(veh=veh, bus=bus, link=spd, node=node_rep, soc=(self.soc + c.soc_obs_bias).clamp(0, 1))

    def _snapshot_and_receive(self):
        c = self.cfg
        snap = self._true_snapshot()
        self.hist.append(snap)
        t = self.t
        B, V, nb, m = self.B, self.V, self.nb, self.m
        # age everything by one step
        if t > 0:
            self.mem_veh_age += 1; self.mem_bus_age += 1; self.mem_link_age += 1
        self.mem_veh_fresh.zero_(); self.mem_bus_fresh.zero_(); self.mem_link_fresh.zero_()
        u = self.s["u_drop"][:, t, :]
        recv = u >= self.drop_p.unsqueeze(1)                              # [B, V+nb+m]
        src_t = t - self.delay                                            # [B]
        valid = src_t >= 0
        # gather the delayed snapshot for every env (delay differs per env)
        for d in range(0, c.delay_hi + 1):
            sel = valid & (self.delay == d)
            if t - d < 0 or not sel.any():
                continue
            sn = self.hist[t - d]
            rv = recv[:, :V] & sel.unsqueeze(1) & self.present
            age = float(d)
            upd = rv & ((self.mem_veh_age > age - 1e-6) | ~self.mem_veh_ever)
            self.mem_veh = torch.where(upd.unsqueeze(-1), sn["veh"], self.mem_veh)
            self.mem_veh_node = torch.where(upd, sn["node"], self.mem_veh_node)
            self.mem_veh_soc = torch.where(upd, sn["soc"], self.mem_veh_soc)
            self.mem_veh_step = torch.where(upd, torch.full_like(self.mem_veh_step, t - d), self.mem_veh_step)
            self.mem_veh_age = torch.where(upd, torch.full_like(self.mem_veh_age, age), self.mem_veh_age)
            self.mem_veh_fresh = torch.where(upd, torch.ones_like(self.mem_veh_fresh), self.mem_veh_fresh)
            self.mem_veh_ever |= upd
            rb = recv[:, V:V + nb] & sel.unsqueeze(1)
            upd = rb & ((self.mem_bus_age > age - 1e-6) | ~self.mem_bus_ever)
            self.mem_bus = torch.where(upd.unsqueeze(-1), sn["bus"], self.mem_bus)
            self.mem_bus_age = torch.where(upd, torch.full_like(self.mem_bus_age, age), self.mem_bus_age)
            self.mem_bus_fresh = torch.where(upd, torch.ones_like(self.mem_bus_fresh), self.mem_bus_fresh)
            self.mem_bus_ever |= upd
            probe = self.s["u_probe"][:, t, :] < c.probe_frac
            rl = recv[:, V + nb:] & probe & sel.unsqueeze(1)
            upd = rl & ((self.mem_link_age > age - 1e-6) | ~self.mem_link_ever)
            self.mem_link = torch.where(upd, sn["link"], self.mem_link)
            self.mem_link_age = torch.where(upd, torch.full_like(self.mem_link_age, age), self.mem_link_age)
            self.mem_link_fresh = torch.where(upd, torch.ones_like(self.mem_link_fresh), self.mem_link_fresh)
            self.mem_link_ever |= upd

    # ------------------------------------------------------------ observation
    def obs(self):
        c = self.cfg
        B, V = self.B, self.V
        pres = self.present.float().unsqueeze(-1)
        age = (self.mem_veh_age.clamp(max=8) / 8.0).unsqueeze(-1)
        cmd1h = torch.nn.functional.one_hot(self.cmd_dest, N_DEST).float()
        veh = torch.cat([pres, self.mem_veh_fresh.unsqueeze(-1), age, self.mem_veh,
                         self.transit.float().unsqueeze(-1), cmd1h, (self.level.float() / 2).unsqueeze(-1)], -1) * pres
        bus = torch.cat([self.mem_bus_fresh.unsqueeze(-1), (self.mem_bus_age.clamp(max=8) / 8).unsqueeze(-1),
                         self.mem_bus[..., :1], (self.mem_bus[..., 1:2] - 1.0) * 10 * self.mem_bus[..., :1],
                         self.mem_bus[..., 2:3],
                         self.mem_bus_ever.float().unsqueeze(-1)], -1)
        odd = (self.s["odd_closed"] & torch.tensor(c.odd_on, device=self.dev)).float()
        link = torch.stack([self.mem_link_fresh, self.mem_link_age.clamp(max=8) / 8, self.mem_link,
                            self.mem_link_ever.float(), odd], -1)
        glob = torch.stack([torch.full((B,), self.t / c.T, device=self.dev), self.present.float().sum(1) / V,
                            torch.full((B,), float(self.minute >= self.dispatch_delay), device=self.dev),
                            torch.full((B,), self.dispatch_delay / 15.0, device=self.dev)], -1)
        return torch.cat([veh.reshape(B, -1), bus.reshape(B, -1), link.reshape(B, -1), glob], -1)

    # --------------------------------------------------------- hidden labels
    def hidden(self):
        """Ground-truth hidden quantities for auxiliary supervision / evaluation."""
        rem = torch.where(self.fault, self.s["repair"] - self.minute, torch.zeros_like(self.s["repair"]))
        # facility remaining outage: max over faulted ancestor lines of remaining repair
        anc = self.w.grid.anc[self.w.fac_bus]                # [K, n]
        fac_rem = (anc.unsqueeze(0) * rem.unsqueeze(1)).amax(2)
        return dict(link_blocked=self.unusable.float(), bus_out=self.bus_out.float(),
                    fac_rem=(fac_rem / 120.0).clamp(max=1.0))

    def episode_metrics(self):
        c, w = self.cfg, self.w
        wens = (self.ens * w.fac_w).sum(1)
        return dict(ens=self.ens.sum(1), wens=wens, ens_fac=self.ens,
                    first_supply=self.first_supply, auc=self.served_curve.mean(1),
                    n_low=self.n_low_total, viol=self.viol_total)
