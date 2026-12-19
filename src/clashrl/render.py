"""Pygame rendering of a World. Works headless (for saving PNGs) or in a window."""

from __future__ import annotations

import math
import os

import pygame

from .world import LEVEL_SIZE, MAP_SIZE, RING, World

TILE = 16
HUD = 56
EDGE = RING * TILE   # the ring around the map where troops can be dropped too
SIZE = (LEVEL_SIZE * TILE, LEVEL_SIZE * TILE + HUD)

COLORS = {
    "grass": (106, 160, 72),
    "grass_alt": (98, 152, 66),
    "ring": (84, 124, 60),
    "red_zone": (90, 130, 60),
    "town_hall": (214, 168, 64),
    "defense": (176, 64, 56),
    "wall": (128, 128, 136),
    "resource": (152, 112, 196),
    "other": (140, 108, 76),
    "rubble": (92, 84, 72),
    "hp_bg": (40, 40, 40),
    "hp": (88, 220, 88),
    "text": (245, 245, 245),
    "hud": (30, 34, 40),
    "banner": (200, 60, 120),
}
TROOP_COLORS = {
    "barbarian": (250, 210, 60),
    "archer": (240, 90, 180),
    "giant": (240, 140, 50),
    "goblin": (90, 200, 90),
    "wall_breaker": (240, 240, 240),
    "balloon": (220, 60, 60),
    "wizard": (90, 150, 250),
    "healer": (250, 250, 170),
    "barbarian_king": (200, 150, 30),
    "dragon": (200, 40, 160),
    "minion": (110, 110, 230),
    "hog_rider": (170, 110, 60),
    "pekka": (60, 70, 120),
    "valkyrie": (230, 120, 40),
    "golem": (150, 150, 140),
    "golemite": (120, 120, 110),
    "archer_queen": (180, 60, 160),
    "baby_dragon": (120, 200, 90),
    "witch": (150, 80, 200),
    "skeleton": (225, 225, 215),
    "spell_skeleton": (225, 225, 215),
    "lava_hound": (230, 100, 30),
    "lava_pup": (240, 140, 60),
    "minion_prince": (70, 70, 160),
    "henchman": (90, 90, 180),
    "miner": (160, 120, 70),
    "bowler": (70, 90, 200),
    "bat": (60, 40, 90),
    "electro_dragon": (90, 160, 255),
    "ice_golem": (170, 220, 255),
    "grand_warden": (230, 200, 90),
    "sneaky_goblin": (40, 120, 40),
    "super_wall_breaker": (200, 120, 60),
    "super_archer": (230, 80, 160),
    "root_rider": (110, 150, 60),
    "furnace": (200, 90, 30),
    "firemite": (255, 140, 40),
    "battle_drill": (150, 130, 110),
    "dragon_duke": (220, 60, 40),
    "thrower": (190, 160, 110),
    "ruin_witch": (120, 90, 140),
    "ruin_knight": (100, 100, 120),
    "troop_launcher": (140, 110, 80),
    "totem": (200, 180, 120),
    "meteor_golem": (130, 80, 60),
    "meteormite": (170, 100, 70),
    "sky_wagon": (150, 120, 90),
    "sneezy": (120, 210, 120),
    "booger": (150, 200, 90),
    "greedy_raven": (60, 60, 80),
}
DEFENDER_COLOR = (150, 60, 200)      # clan castle troops
TROOP_RADIUS = {"giant": 5, "balloon": 6, "healer": 5, "barbarian_king": 6, "dragon": 7, "hog_rider": 4,
                "pekka": 6, "valkyrie": 4, "golem": 8, "golemite": 5, "archer_queen": 6,
                "baby_dragon": 5, "witch": 4, "lava_hound": 8, "minion_prince": 6, "henchman": 5,
                "miner": 4, "bowler": 5, "bat": 2, "electro_dragon": 7, "ice_golem": 7, "grand_warden": 6,
                "super_wall_breaker": 4, "super_archer": 4, "root_rider": 6, "furnace": 6, "firemite": 2,
                "battle_drill": 5, "dragon_duke": 7, "thrower": 5, "ruin_witch": 5, "ruin_knight": 6,
                "troop_launcher": 6, "totem": 6, "meteor_golem": 8, "meteormite": 6, "sky_wagon": 6,
                "sneezy": 4, "booger": 3, "greedy_raven": 4,
                "longshot": 6, "smasher": 7, "logger": 6}
DEFENSE_LABEL = {"cannon": "C", "archer_tower": "A", "mortar": "M", "air_defense": "AD",
                 "wizard_tower": "W", "air_sweeper": "AS", "hidden_tesla": "T", "bomb_tower": "BT",
                 "x_bow": "X", "inferno_tower": "IT", "eagle_artillery": "EA", "crafting_station": "CS",
                 "scattershot": "SS", "monolith": "MO", "spell_tower": "ST", "ricochet_cannon": "RC",
                 "multi_archer_tower": "MA", "multi_gear_tower": "MG", "firespitter": "FS",
                 "revenge_tower": "RV", "super_wizard_tower": "SW", "spiky_tower": "SP", "firecracker_tower": "FC"}
HIDDEN_COLOR = (95, 115, 80)         # a hidden tesla that has not shown itself yet
TRAP_COLORS = {"armed": (70, 70, 70), "triggered": (255, 200, 0), "spent": (60, 100, 50)}
SPELL_FLASH = 0.6  # seconds a spell stays drawn


class Renderer:
    def __init__(self, headless: bool = False, fps: int = 30):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        self.fps = fps
        self.headless = headless
        if headless:
            self.screen = pygame.Surface(SIZE)
        else:
            self.screen = pygame.display.set_mode(SIZE)
            pygame.display.set_caption("clash-rl")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("menlo", 13)
        self.small = pygame.font.SysFont("menlo", 10, bold=True)

    def draw(self, w: World, caption: str = "") -> None:
        s = self.screen
        s.fill(COLORS["ring"])
        o = EDGE
        pygame.draw.rect(s, COLORS["grass"], (o, o, MAP_SIZE * TILE, MAP_SIZE * TILE))
        red = w.deploy_mask()
        for x in range(MAP_SIZE):
            for y in range(MAP_SIZE):
                if not red[x, y]:
                    pygame.draw.rect(s, COLORS["red_zone"], (o + x * TILE, o + y * TILE, TILE, TILE))
                elif (x + y) % 2:
                    pygame.draw.rect(s, COLORS["grass_alt"], (o + x * TILE, o + y * TILE, TILE, TILE))

        for b in w.buildings:
            r = pygame.Rect(o + b.x * TILE + 1, o + b.y * TILE + 1, b.size * TILE - 2, b.size * TILE - 2)
            if not b.alive:
                pygame.draw.rect(s, COLORS["rubble"], r)
                continue
            # This is the developer's view: a tesla still in hiding is drawn, in a dull color.
            hidden = getattr(b, "hidden", False)
            pygame.draw.rect(s, HIDDEN_COLOR if hidden else COLORS.get(b.stats.category, COLORS["other"]), r)
            if b.stats.is_defense:
                cx, cy = b.center
                lbl = self.small.render(DEFENSE_LABEL.get(b.stats.name, "D"), True, COLORS["text"])
                s.blit(lbl, lbl.get_rect(center=(o + cx * TILE, o + cy * TILE)))
                if b.target is not None and b.target.alive:
                    pygame.draw.line(s, (255, 80, 80), (o + cx * TILE, o + cy * TILE),
                                     (o + b.target.x * TILE, o + b.target.y * TILE), 1)
            frac = b.hp / b.stats.hp
            if frac < 1 and not b.stats.is_wall:
                pygame.draw.rect(s, COLORS["hp_bg"], (r.x, r.y - 4, r.w, 3))
                pygame.draw.rect(s, COLORS["hp"], (r.x, r.y - 4, int(r.w * frac), 3))

        # Hero banners: posts for the defending heroes, never targeted.
        for b in getattr(w, "banners", ()):
            r = pygame.Rect(o + b.x * TILE + 3, o + b.y * TILE + 3, b.size * TILE - 6, b.size * TILE - 6)
            pygame.draw.rect(s, COLORS["banner"], r, 2)

        # Traps: this is the developer's view, so hidden (armed) ones are drawn too.
        for trap in w.traps:
            color = TRAP_COLORS[trap.state]
            cx, cy = o + int(trap.px * TILE), o + int(trap.py * TILE)
            pygame.draw.line(s, color, (cx - 4, cy - 4), (cx + 4, cy + 4), 2)
            pygame.draw.line(s, color, (cx - 4, cy + 4), (cx + 4, cy - 4), 2)

        # A spell stays drawn for as long as it acts (a moment for one strike).
        for cast in w.spells_cast:
            if w.time - cast.time <= max(SPELL_FLASH, getattr(cast, "duration", 0.0)):
                pygame.draw.circle(s, (255, 255, 120), (o + int(cast.x * TILE), o + int(cast.y * TILE)),
                                   int(cast.radius * TILE), 2)

        # An air sweeper's gust: a line the way it blew, for a moment.
        for at, bid, aim in getattr(w, "gusts", ()):
            if w.time - at <= SPELL_FLASH:
                b = w.buildings[bid]
                start = (o + int(b.center[0] * TILE), o + int(b.center[1] * TILE))
                end = (o + int((b.center[0] + b.stats.range * math.cos(aim)) * TILE),
                       o + int((b.center[1] + b.stats.range * math.sin(aim)) * TILE))
                pygame.draw.line(s, (200, 230, 255), start, end, 2)

        # Shots in flight: a dot, with a ring where a splash shot will land.
        for p in getattr(w, "projectiles", ()):
            pos = (o + int(p.x * TILE), o + int(p.y * TILE))
            pygame.draw.circle(s, (30, 30, 30), pos, 3 if p.splash > 0 else 2)
            if p.splash > 0:
                land = (o + int(p.target_x * TILE), o + int(p.target_y * TILE))
                pygame.draw.circle(s, (255, 170, 60), land, int(p.splash * TILE), 1)

        # Ground troops first, air troops on top (drawn with a white ring).
        for t in sorted(w.troops, key=lambda t: t.stats.flying):
            if not t.alive:
                continue
            rad = TROOP_RADIUS.get(t.stats.name, 3)
            pos = (o + int(t.x * TILE), o + int(t.y * TILE))
            pygame.draw.circle(s, TROOP_COLORS.get(t.stats.name, (255, 255, 255)), pos, rad)
            pygame.draw.circle(s, (255, 255, 255) if t.stats.flying else (20, 20, 20), pos, rad, 1)

        # Clan castle troops that are out.
        for t in getattr(w, "defenders", ()):
            if t.alive:
                pos = (o + int(t.x * TILE), o + int(t.y * TILE))
                pygame.draw.circle(s, DEFENDER_COLOR, pos, TROOP_RADIUS.get(t.stats.name, 3))
                pygame.draw.circle(s, (255, 255, 255) if t.stats.flying else (20, 20, 20), pos,
                                   TROOP_RADIUS.get(t.stats.name, 3), 1)

        # HUD
        top = LEVEL_SIZE * TILE
        pygame.draw.rect(s, COLORS["hud"], (0, top, SIZE[0], HUD))
        line1 = (f"t={w.time:5.1f}s  destruction={w.destruction * 100:5.1f}%  "
                 f"stars={'*' * w.stars}{'.' * (3 - w.stars)}")
        line2 = "  ".join(f"{k}:{v}" for k, v in w.army_left.items())
        s.blit(self.font.render(line1, True, COLORS["text"]), (8, top + 6))
        s.blit(self.font.render(line2 + ("   " + caption if caption else ""), True,
                                COLORS["text"]), (8, top + 28))

    def show(self) -> bool:
        """Flip the window; returns False if the user closed it."""
        if self.headless:
            return True
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
        pygame.display.flip()
        self.clock.tick(self.fps)
        return True

    def save(self, path: str) -> None:
        pygame.image.save(self.screen, path)

    def close(self) -> None:
        pygame.quit()
