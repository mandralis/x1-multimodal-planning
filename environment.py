import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

# ========= Utilities =========
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def in_polygon(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-10)
            if x_int > x:
                inside = not inside
    return inside

# ========= World/Regions =========
class Region:
    def __init__(self, polygon, allow_walk=True, allow_drive=True, allow_fly=True, name=""):
        self.polygon = polygon
        self.allow_walk = allow_walk
        self.allow_drive = allow_drive
        self.allow_fly = allow_fly
        self.name = name

    def contains(self, p):
        return in_polygon(p, self.polygon)

class World:
    def __init__(self, bounds):
        self.bounds = bounds  # rectangle [(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]
        self.regions = []

    def add_region(self, region):
        self.regions.append(region)

    def allowed(self, p, mode):
        if not in_polygon(p, self.bounds):
            return False
        for r in self.regions:
            if r.contains(p):
                if mode == "walk": return r.allow_walk
                if mode == "drive": return r.allow_drive
                if mode == "fly":  return r.allow_fly
        # default: allowed if not in a special region
        return True

# ========= Environment =========
class MultiModalEnv:
    def __init__(self, world, start_h, start_m4, goal):
        self.world = world
        self.h = start_h
        self.m4 = start_m4
        self.attached = True  # starts attached
        self.goal = goal

        # speeds 
        self.walk_speed  = 0.3
        self.drive_speed = 0.6
        self.fly_speed   = 1.2

        # trails for visualization (raw positions if you still want them)
        self.h_trail  = [self.h]
        self.m4_trail = [self.m4]

        # Each list holds tuples of ((x0,y0), (x1,y1))
        self.segs = {
            "walk_together": [],   # humanoid & M4 together while attached
            "humanoid_walk": [],   # humanoid alone while detached
            "m4_drive": [],        # M4 driving alone
            "m4_fly": []           # M4 flying alone
        }

    def _record(self):
        self.h_trail.append(self.h)
        self.m4_trail.append(self.m4)

    def _add_seg(self, key, p0, p1):  # NEW
        if p0 != p1:
            self.segs[key].append((p0, p1))

    def move_humanoid(self, dx, dy):
        p0_h = self.h
        new = (self.h[0] + dx, self.h[1] + dy)
        if not self.world.allowed(new, "walk"):
            return False
        self.h = new
        if self.attached:
            # When attached, M4 moves with humanoid: log as walking together
            p0_m4 = self.m4
            self.m4 = new
            self._add_seg("walk_together", p0_h, new)
        else:
            # Humanoid walking alone
            self._add_seg("humanoid_walk", p0_h, new)
        self._record()
        return True

    def move_m4(self, dx, dy, mode):
        if self.attached:
            return False
        p0_m4 = self.m4
        new = (self.m4[0] + dx, self.m4[1] + dy)
        if not self.world.allowed(new, mode):
            return False
        self.m4 = new
        # Log segment by mode
        if mode == "drive":
            self._add_seg("m4_drive", p0_m4, new)
        elif mode == "fly":
            self._add_seg("m4_fly", p0_m4, new)
        else:
            # Fallback (shouldn't happen): store as generic humanoid walk
            self._add_seg("humanoid_walk", p0_m4, new)
        self._record()
        return True

    def attach(self):
        if dist(self.h, self.m4) < 0.5:
            self.attached = True
            self.m4 = self.h
            self._record()
            return True
        return False

    def detach(self):
        self.attached = False
        self._record()

    def is_goal(self):
        return dist(self.h, self.goal) < 0.5 and dist(self.m4, self.goal) < 0.5

# ========= Visualization =========

def plot_env(env, show_trail=True, title="Multimodal Environment"):
    world = env.world
    goal = env.goal

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Draw world bounds
    bx = [world.bounds[i][0] for i in [0, 1, 2, 3, 0]]
    by = [world.bounds[i][1] for i in [0, 1, 2, 3, 0]]
    ax.plot(bx, by, linewidth=1, color='black')

    # Color + label regions by capability
    legend_handles = {}
    for r in world.regions:
        if r.allow_walk and r.allow_drive and not r.allow_fly:
            fc = 'tab:orange'; label = 'No-Fly (walk/drive)'
        elif r.allow_walk and not r.allow_drive and r.allow_fly:
            fc = 'tab:green';  label = 'No-Drive (walk/fly)'
        elif not r.allow_walk and not r.allow_drive and r.allow_fly:
            fc = 'tab:blue';   label = 'Fly-Only'
        else:
            fc = 'tab:gray';   label = 'Other region'

        poly = MplPolygon(r.polygon, closed=True, facecolor=fc, alpha=0.35, edgecolor='k', linewidth=1)
        ax.add_patch(poly)
        cx = sum(p[0] for p in r.polygon) / len(r.polygon)
        cy = sum(p[1] for p in r.polygon) / len(r.polygon)
        ax.text(cx, cy, r.name or label, ha='center', va='center', fontsize=8)
        legend_handles[label] = fc

    style = {
        "walk_together": dict(color="purple", linewidth=2.5, linestyle="-", label="Humanoid & M4 walking (attached)"),
        "humanoid_walk": dict(color="gray",   linewidth=1.2, linestyle="-", label="Humanoid walking alone"),
        "m4_drive":      dict(color="orange", linewidth=2.0, linestyle="--", label="M4 driving"),
        "m4_fly":        dict(color="blue",   linewidth=2.0, linestyle=":",  label="M4 flying"),
    }

    if show_trail:
        for key, segs in env.segs.items():
            st = style[key]
            for (p0, p1) in segs:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], **st)

    # Current positions
    ax.scatter([env.h[0]],  [env.h[1]],  s=70, marker='s', label='Humanoid', zorder=5)
    ax.scatter([env.m4[0]], [env.m4[1]], s=70, marker='^', label='M4', zorder=5)

    # Goal
    ax.scatter([goal[0]], [goal[1]], s=100, marker='*', label='Goal', zorder=6)

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    for lbl, color in legend_handles.items():
        handles.append(plt.Line2D([0], [0], linewidth=8, color=color, alpha=0.35))
        labels.append(lbl)

    ax.legend(handles, labels, loc='best', ncol=1)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(world.bounds[0][0], world.bounds[2][0])
    ax.set_ylim(world.bounds[0][1], world.bounds[2][1])
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.tight_layout()
    plt.show()

# ========= Demo  =========
if __name__ == "__main__":
    # World bounds
    world = World([(0, 0), (40, 0), (40, 22), (0, 22)])

    # 1) Building interior (NO FLY)
    building = Region(
        polygon=[(8, 4), (24, 4), (24, 16), (8, 16)],
        allow_walk=True, allow_drive=True, allow_fly=False,
        name="Building (no-fly)"
    )
    world.add_region(building)

    # 2) Stairs (NO DRIVE)
    stairs = Region(
        polygon=[(2, 10), (7, 10), (7, 14), (2, 14)],
        allow_walk=True, allow_drive=False, allow_fly=True,
        name="Stairs (no-drive)"
    )
    world.add_region(stairs)

    # 3) Elevated platform (FLY-ONLY)
    platform = Region(
        polygon=[(30, 15), (38, 15), (38, 20), (30, 20)],
        allow_walk=False, allow_drive=False, allow_fly=True,
        name="Platform (fly-only)"
    )
    world.add_region(platform)

    # Start attached; goal on the platform to force a detach + fly
    start_h = (10, 15)
    start_m4 = (10, 15)
    goal = (34, 17)
    env = MultiModalEnv(world, start_h, start_m4, goal)

    # --- Simple Example ---
    env.move_humanoid(0.0, 3.0)          # humanoid walks north out of building (attached => walk_together)
    env.detach()                         # detach M4
    env.move_m4(15.0, 0.0, mode="drive") # M4 drives east along building
    env.move_m4(7.0,  0.0, mode="fly")   # M4 flies up onto platform
    env.move_humanoid(-5.0,0.0)          # humanoid walks west alone
    env.move_humanoid(0.0,-7.0)          # humanoid walks up stairs alone

    # Plot the scene
    plot_env(env, show_trail=True)
