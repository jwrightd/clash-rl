"""Record attacks tick by tick and bake them into a standalone HTML replay viewer.

A replay is plain JSON: a static description of the base plus one compact
frame per sim tick. The viewer (replay_viewer.html) can then scrub freely,
because every frame is stored, not just the moments the agent acted.

Replay format (everything marked "optional" may be missing: old replays, and
replays of a sim without that feature, still load):

    {"label", "seed", "result": {"destruction", "stars", "th_destroyed", "time"},
     "static": {"map_size", "tick", "troop_types": [name], "army": {name: n},
                "ring": tiles of deploy ring around the map,                     optional
                "troop_info": {name: {"flying", "range", "housing", "splash",
                                      "death_radius", "suicide",
                                      "hero", "heal", "heal_radius", "jumps",   from "hero" on optional:
                                      "splits_into",     what it breaks into when it falls (golem)
                                      "summons",         what it raises as it goes (witch)
                                      "tantrum",         a baby dragon's radius: alone in it, it rages
                                      "bounce",          tiles a bowler's boulder rolls on past what it hits
                                      "burrows",         a miner: it goes underground between targets
                                      # town hall 11, each only on the units it applies to:
                                      "chain", "chain_distance"   an electro dragon: buildings one hit
                                                         goes through, each this close to the last
                                      "strikes", "strike_radius"  bolts it lets loose as it dies
                                      "slow"             an ice golem: share of its rate a defense
                                                         it hits loses
                                      "freeze", "freeze_radius"   seconds and tiles of its freeze as
                                                         it falls attacking ...
                                      "freeze_defense", "freeze_radius_defense"   ... and defending
                                      "cloak"            a sneaky goblin: seconds unseen after the drop
                                      "pierce"           a super archer: tiles her arrow flies on
                                      "super_of"         a super troop: the troop it is a boost of
                                      "support", "aura",     the Grand Warden: he follows the army,
                                                         and the reach of his aura
                                      # town hall 12, each only on the units it applies to:
                                      "siege"            a siege machine (no camp space; the first one
                                                         dropped carries the clan castle troops)
                                      "goal"             where it heads ("town_hall": the wall wrecker
                                                         and the battle blimp break apart there)
                                      "slam"             a stone slammer: the reach of its second blow
                                      "mites"            a yeti: how many yetimites he carries
                                                         ("summons" names them)
                                      "hunts", "poison"  a headhunter: she goes for the base's heroes,
                                                         and her poison's damage per second
                                      # town hall 13, each only on the units it applies to:
                                      "ward"             an apprentice warden: percent more hit points
                                                         a unit in his aura has ("aura": its reach)
                                      "spawns", "lifetime"   a siege barracks: [[troop, n]] it lets out
                                                         over its lifetime (seconds)
                                      "logs", "log_hits" a log launcher: tiles a log rolls, buildings
                                                         it hits at most
                                      "fights"           the royal champion: she takes on the base's
                                                         units too
                                      "shield"           her seeking shield: targets one throw hits
                                      # town hall 14, each only on the units it applies to:
                                      "pet", "pet_radius"    a pet: how it picks its target ("near":
                                                         within pet_radius tiles of its hero,
                                                         "hero_target", "heal_hero"); it comes
                                                         down with its hero (a summons "by" him)
                                      "rage"             a mighty yak: seconds it is enraged when
                                                         its hero falls
                                      "aura_hits", "aura_every"   an electro titan: the damage her
                                                         aura ("aura": its reach) does every
                                                         aura_every seconds
                                      "heal_chain", "heal_bounce"   a druid: units one heal reaches,
                                                         each this close to the one before
                                      "turns_into", "turns_after"   a druid: what he turns into, and
                                                         after how many seconds (sooner if his hit
                                                         points run out)
                                      "burst", "burst_gap", "fire"   a flame flinger: shots in a burst,
                                                         seconds apart; each leaves a fire
                                                         [radius, seconds, damage per second]
                                      # town hall 15, each only on the units it applies to:
                                      "wall_hit", "wall_speed"   a root rider: her hit on a wall piece,
                                                         and how many seconds apart
                                      "fire"             a firemite (a furnace's "summons"): the fire
                                                         it leaves where it lands, as above
                                      "stun", "stun_radius"   a battle drill or diggy: seconds it stuns
                                                         defenses as it comes up (stun_radius 0: the
                                                         one it came up at)
                                      "wall_break"       a battle drill: wall pieces this near break
                                                         as it comes up
                                      "cone"             the Dragon Duke's flame blower: [reach,
                                                         width in degrees, damage]
                                      "heart", "mend"    his fire heart: [radius, damage] of its
                                                         blast where he is knocked out, and the hit
                                                         points a second it heals him
                                      "revive"           a phoenix: seconds its hero is back unhurt
                                                         ("tantrum" on the Duke is his royal rampage)
                                      # town hall 16, each only on the units it applies to:
                                      "rubble", "clear", "rise", "knights"   a ruin witch: what she
                                                         raises from rubble, the seconds she clears
                                                         one and it then takes to come out, how
                                                         many she raises before she is gone
                                      "barrel", "barrels", "group"   a troop launcher: [[troop, n]] in
                                                         a barrel, barrels it throws over its
                                                         "lifetime", the reach of the group it
                                                         throws them at
                                      "decoy"            a totem: every defense may go for it
                                      "hides"            a spirit fox: [seconds it hides itself and
                                                         its hero, every this many seconds]
                                      "wash"             an angry jelly: seconds its hero goes for
                                                         defenses (and it cannot be seen)
                                      # town hall 17, each only on the units it applies to:
                                      "hurls", "rejoin"  a meteor golem: what each hit throws (it comes
                                                         apart into two of them), [tiles apart the
                                                         halves join again, seconds it then takes no
                                                         damage]
                                      "wagon", "throws"  a sky wagon: [[troop, n, level]] in each barrel
                                                         it throws at a defense, barrels before it
                                                         breaks apart
                                      "boogers", "booger_every", "booger_max", "keep_away"   Sneezy:
                                                         what she sneezes, every this many seconds,
                                                         at most this many alive, and how near her
                                                         hero she keeps while he is up
                                      # town hall 18, each only on the units it applies to:
                                      "guardian", "patrol"   a guardian (the base's unit at its
                                                         post: the town hall at 18, the guardian
                                                         shrine from 19): it goes for attacking
                                                         units this near its post
                                      "poison_share"     share of a poison's damage that hurts it
                                      "both"             the smasher: his splash reaches ground and
                                                         air units together
                                      "death_air"        the longshot: his blast as he falls
                                                         ("death_radius") reaches air units too
                                      "hall_rage"        the smasher: [speed added, damage
                                                         multiplier] once the town hall falls
                                      "death_rage"       the smasher: [radius, seconds, boost] of
                                                         the rage he leaves for the base's
                                                         defenses where he falls
                                      "log"              the logger: [tiles its log rolls on past
                                                         its target, tiles it knocks units back]
                                      ("pet": "resources_near", a greedy raven: it goes for the
                                                         resource building nearest its hero within
                                                         "pet_radius" tiles of him)
                                      }},
                "spell_info": {name: {"radius", "housing", "stun", "damage",     optional
                                      "effect", "duration", "interval",
                                      "summons",         what it calls (a bat spell: "bat")
                                      "reduction",       an ice block: share of the damage the units
                                                         in it do not take
                                      "share",           a revive spell: share of his hit points a
                                                         hero comes back with
                                      "anger",           an angry spell: seconds a unit goes for
                                                         defenses after its last pulse
                                      "landing_stun",    a totem spell: seconds it stuns what it
                                                         lands on ("summons": the totem)
                                      "speed"}},         a heroic spell: what it adds to speed (the
                                                         units in it also take "reduction" less
                                                         damage and ground units walk over walls,
                                                         for "duration" seconds)
                "buildings": [{"id", "name", "category", "x", "y", "size",
                               "level", "range", "min_range", "splash",
                               "air", "ground",
                               # optional, only on the buildings they apply to:
                               "hidden": true           not visible until it reveals itself
                               "trigger_radius"         what makes it reveal / send troops out
                               "facing", "cone", "gust_arc", "push"   an air sweeper: where it
                                                        points (radians, 0 = +x, pi/2 = +y), how
                                                        far it can turn in all and how wide one
                                                        gust is (degrees), how far it pushes
                               "garrison": [[troop, level]]   defending troops inside at the start
                               "mode"                   an X-Bow's mode ("ground", "ground_and_air"),
                                                        an inferno tower's ("single", "multi")
                               "ramp_times"             a single-mode inferno: seconds on one target
                                                        until its damage steps up, twice
                               "max_targets"            a multi-mode inferno: beams at once
                               "death_radius", "death_delay"   a bomb tower: it blows up this far
                                                        around, this many seconds after it falls
                               "slots"                  a hero hall: heroes it holds
                               "activation", "burst", "shock_radius"   an eagle artillery: housing
                                                        space the attacker puts down before it
                                                        wakes, shells in a burst, the reach of
                                                        each shell's shockwave
                               "weapon", "wake_at"      a town hall with a weapon (the Giga Tesla,
                                                        town hall 12): asleep until the town hall
                                                        is hit or this destruction percent is
                                                        reached; awake, a defense with
                                                        "max_targets" beams (and "death_radius",
                                                        "death_delay": its blast as it falls)
                               "death_slow", "death_slow_time"   town hall 13 (the Giga Inferno): its
                                                        blast slows the units it reaches by this
                                                        share, for this many seconds
                               "scatter": [cone, inner, outer]   a scattershot: its rock hits the
                                                        target, then a cone of `cone` degrees behind
                                                        it (seen from the scattershot), `inner`
                                                        then `outer` tiles deep
                               "death_poison"           town hall 14 (the Giga Inferno): its blast
                                                        leaves a poison cloud (up to this much
                                                        damage a second; "pc" says where and how long)
                               "repair", "repair_range", "repair_speed"   an armed builder's hut
                                                        (level 2 on): its builder gives back
                                                        `repair` hit points a second, in hits
                                                        repair_speed seconds apart, to buildings
                                                        within repair_range tiles of the hut
                               "bonus"                  town hall 15 (the monolith): percent of its
                                                        target's hit points each shot adds
                               "tower", "spell_radius", "spell_time", "recharge", "dwell",
                               "boost", "poison_dps", "poison_slow"   a spell tower ("mode" is
                                                        its spell: rage, poison or invisibility):
                                                        the spell's radius and seconds, the wait
                                                        after it, how long units must stay in
                                                        range before rage or poison goes off, a
                                                        rage's boost (a share), a poison's damage
                                                        a second and slow (a share)
                               "ricochet": [targets, reach, decay]   town hall 16 (a ricochet
                                                        cannon): units one ball hits, each within
                                                        reach tiles of the last, each this share
                                                        weaker
                               "archers"                a multi-archer tower: arrows a volley,
                                                        spread over its nearest units
                               "artillery", "fire"      town hall 17 (the inferno artillery, a
                                                        "weapon" awake from the start): volleys of
                                                        "max_targets" fireballs, each leaving a fire
                                                        pool [radius, seconds, most damage a second,
                                                        seconds in fire to reach it]
                               "bursts": [shots, gap, pause]   a multi-gear tower in fast_attack
                                                        mode ("mode"; long_range otherwise) or a
                                                        firespitter: shots in a burst, seconds
                                                        apart, then a pause
                               "facing", "arc", "line"  a firespitter: where it faces (radians, as
                                                        an air sweeper), the arc it covers (degrees),
                                                        [units one fireball burns, tiles either
                                                        side of its line]
                               "guardian"               town hall 18 (the town hall, no weapon from
                                                        18) or a guardian shrine (from 19): the
                                                        guardian whose post it is (the layout's
                                                        mode on it); he is in "defenders" with
                                                        this building as his home
                               "stage_at", "stages"     a revenge tower: it does nothing until
                                                        stage_at[0] buildings are destroyed, then
                                                        moves to stage k at stage_at[k - 1] ("rg");
                                                        stages[k - 1] = [range, seconds between
                                                        shots, damage a shot, units a shot hits
                                                        (the first, then bounces, "rc"), reach of
                                                        a bounce, share each bounce loses]
                               "zap": [targets, reach, share]   a super wizard tower: its bolt
                                                        hits its target and up to targets - 1 more
                                                        units within reach tiles of it, each
                                                        taking `share` less ("zp")
                               "hall_troops": [troop, count, group]   town hall 19: the troops it
                                                        holds (also in "garrison"), and how many
                                                        come out at a time, like clan castle
                                                        troops ("defenders", home = the town hall)
                               "spikes": [share, spin_up]   a spiky tower: it never shoots; each
                                                        hit an attacking unit lands on it is
                                                        answered with this share of the unit's
                                                        full hit points ("sk"), from spin_up
                                                        seconds after an attacker first comes in
                                                        range (it wakes: "aw")
                               "scatter_both"           a firecracker tower (with "scatter"): its
                                                        cone reaches ground and air units alike
                               }],
                "banners": [{"id", "name", "x", "y", "size", "hero"}],   optional: hero banners,
                                                  the posts of the defending heroes (ids are
                                                  negative: they are not buildings; "hero" is the
                                                  one standing there, when there is one)
                "hero_modes": {hero: mode},       optional: a hero's mode ({"grand_warden": "air"})
                "castle_troops": [[troop, level]],   optional: the attacker's own clan castle troops
                                                  (town hall 12: the first siege machine carries them)
                "traps": [{"id", "name", "x", "y", "level", "trigger_radius",   optional
                           "splash", "delay", "speed", "air", "ground",
                           "size", "min_housing",                                the rest optional
                           "spawned", "mode",     a skeleton trap: how many skeletons, and the
                                                  layer it watches ("ground" or "air")
                           "duration", "pull",    a tornado trap: seconds it turns, and how
                                                  fast it pulls (tiles a second)
                           "visible", "group_housing", "knockback", "damage"}],   a giga bomb
                                                  (town hall 17): the attacker sees it; set off
                                                  by this much housing space in its trigger
                                                  radius, it hits everything in its splash and
                                                  knocks it back this many tiles
                "projectiles": bool},      optional: the sim reported shots in flight
     "deploys": [{"frame", "t", "troop", "x", "y", "id",          a troop (or hero), or
                  "carries", "back", "hp"}                  optional: "carries": true on the siege
                                                     machine the clan castle troops ride in
                                                     (World.castle_carrier); "back": true on a
                                                     unit a recall spell took back, dropped
                                                     again ("hp": the hit points it kept, a
                                                     fraction)
                 {"frame", "t", "troop", "x", "y", "spell": true, "level", "radius"}],
     "spells": [{"frame", "t", "name", "level", "x", "y", "radius",             optional
                 "stun", "stunned": [building id],
                 "effect", "duration",               a lasting spell: seconds it keeps acting
                                                     (a jump: how long walls stay open; a freeze:
                                                     how long things stay frozen; a skeleton
                                                     spell: how long skeletons keep coming)
                 "walls": [wall id],                 a jump spell: the walls it opened
                 "recalled": [troop id],             a recall spell: the units it took back
                 "totem"}],                          a totem spell: the totem's unit id (the
                                                     defenses it reached are in "stunned", for its
                                                     "stun" seconds)
     "abilities": [{"frame", "t", "hero", "id", "x", "y", "auto"}],             optional: a hero's
                                                     ability went off (auto: as he fell)
     "summons": [{"frame", "t", "troop", "x", "y", "id", "n",                   optional: troops that
                  "by", "from", "castle"}],          were not dropped from the army (ids id ..
                                                     id + n - 1): a hero's ability brought them,
                                                     a witch raised them, a golem or lava hound
                                                     broke into them, a skeleton or bat spell
                                                     called them, a clone spell copied them.
                                                     "by" names that (a hero, troop or spell),
                                                     "from" is its unit id (-1: a spell or not
                                                     known); both optional. "castle": true on
                                                     the attacker's own clan castle troops: "by"
                                                     is the siege machine that carried them (its
                                                     id in "from"), or "clan_castle" (from -1)
                                                     when they were dropped without one
     "revives": [{"frame", "t", "hero", "id", "was", "how", "x", "y"}],         optional (town hall
                                                     15): a hero brought back. how = "spell" (a
                                                     revive spell: he is a new unit, "id"; "was"
                                                     is the unit that fell) or "phoenix" (his
                                                     pet's egg: the same unit, unhurt for a
                                                     while, then he falls for good and the
                                                     phoenix hatches)
     "defenders": [{"frame", "t", "troop", "level", "id", "x", "y", "home",     optional: the base's
                    "hero", "by", "from"}],          own units, when each came out (home =
                                                     building id of its castle or hero hall;
                                                     by / from as in "summons", for the ones
                                                     another defending unit raised or broke into)
     "frames": [{"t", "d": destruction, "s": stars,
                 "b":  [[building id, hp fraction]]      only the ones that changed
                 "tr": [[id, type index, x, y, hp fraction, target id, wall id, flags]]
                                                         flags: 1 = flying, 2 = boosted (rage),
                                                         4 = not from the army (see "summons"),
                                                         8 = hasted, 16 = frozen, 32 = poisoned,
                                                         64 = invisible, 128 = slowed by a dark
                                                         orb, 256 = in a tantrum (baby dragon),
                                                         512 = underground (a miner; not also 64),
                                                         1024 = a clone (it vanishes in time),
                                                         2048 = has life gem hit points (in a
                                                         Grand Warden's aura), 4096 = takes no
                                                         damage (his eternal tome), 8192 = its
                                                         poison is a headhunter's (with 32),
                                                         16384 = has an apprentice warden's
                                                         aura hit points, 32768 = in an ice
                                                         block (with 16: it stands still and
                                                         takes less damage), 65536 = a phoenix
                                                         that is still an egg (it rides with its
                                                         hero; nothing can see or hurt it),
                                                         131072 = angry (an angry spell: it goes
                                                         for defenses), 262144 = a hero an angry
                                                         jelly sends after defenses, 524288 =
                                                         burning in an inferno artillery's fire
                                                         pool, 1048576 = under a heroic spell
                                                         (faster, takes less damage, a ground unit
                                                         walks over walls; not also 32768); 128 on
                                                         an attacking unit: slowed by the Giga
                                                         Inferno
                 "sh": [[defense id, troop id]]          who each defense aims at
                 "fd": [[defense id, troop id, x, y]]    defense shots this tick
                 "ft": [[troop id, building id, x, y, exploded]]  troop hits this tick
                 # The rest are optional and left out of a frame when empty.
                 "tp": [[trap id, state, px, py, triggered at, troop id]]
                                                         traps that changed: state is
                                                         0 armed, 1 triggered, 2 spent;
                                                         px, py is where it is now (an
                                                         air bomb flies to its target)
                 "dd": [[troop id, x, y, flags]]         troops that died this tick;
                                                         flags: 1 = thrown out by a
                                                         spring trap, 2 = blew itself up,
                                                         4 = a clone whose time ran out
                                                         (it vanished: no death), 8 = a
                                                         siege machine that broke apart at
                                                         its goal, was opened or whose time
                                                         ran out (not lost; World.siege_breaks),
                                                         16 = taken back by a recall spell
                                                         (not lost: it can be dropped again),
                                                         32 = a druid that turned into a bear
                                                         (World.transforms; the bear is a
                                                         summons "by" the druid), 64 = a
                                                         furnace that burnt out (its time ran
                                                         out; not lost), 128 = a meteor golem
                                                         that came apart into two meteormites,
                                                         256 = meteormites that joined back into
                                                         a meteor golem (neither is lost)
                 "bs": [[building id, seconds]]          defenses that are stunned
                 "pj": [[id, x, y, target x, target y, kind, splash, start x, start y]]
                                                         shots in flight (kind = name of
                                                         what fired it; the start is
                                                         there only when the sim says)
                 "df": [[id, type index, x, y, hp fraction, troop id, flags]]
                                                         the base's units on the field and
                                                         the troop each is after (-1 = none);
                                                         flags as in "tr"
                 "dk": [[defender id, x, y]]             defending units that died this tick
                 "tf": [[troop id, defender id]]         troops that are after a defending unit
                 "uh": [[side, from id, to id, x, y, to x, to y]]
                                                         unit hits unit this tick: side 0 =
                                                         a troop hits a defender, 1 = the
                                                         other way round
                 "hl": [[healer id, patient id, state]]  0 = on her way, 1 = healing,
                                                         2 = a pulse landed this tick
                 "gu": [[air sweeper id, direction]]     gusts blown this tick (radians)
                 "rv": [building id]                     hidden buildings that showed themselves
                 "bc": [building id]                     defenses a dark orb slowed
                 "ob": [[x, y, dx, dy]]                  dark orbs in flight, and where they go
                 "ib": [[inferno id, heat, troop id, ...]]   inferno towers with a beam on: heat
                                                         0 = winding up (no beam yet), 1..3 =
                                                         the damage step of a single beam (a
                                                         multi-mode tower's beams are 1), then
                                                         every troop a beam is on (single: one)
                 "aw": [building id]                     eagle artilleries (and Giga Teslas)
                                                         that woke up this tick
                 "ch": [[troop id, building id, ...]]    an electro dragon's bolt this tick, and
                                                         the buildings it went through in order
                                                         (World.chain_hits)
                 "eb": [[troop id, x, y]]                bolts a falling electro dragon let loose
                                                         this tick, where each landed
                                                         (World.death_bolts)
                 "wt": housing space put down            what an eagle artillery counts toward
                                                         waking (World.deployed_weight), in the
                                                         frames it changed (only with an eagle)
                 "bi": [building id]                     the ones of "bc" an ice golem slowed
                 # town hall 12:
                 "og": [[building id, frames]]           buildings an overgrowth spell tangled
                                                         (or tangled for longer) this tick: they
                                                         stay out of the fight in this frame and
                                                         the next frames - 1
                 "sb": [[troop id, x, y]]                bombs a battle blimp dropped this tick
                 # town hall 13:
                 "rs": [[champion id, kind, id, ...]]    a seeking shield thrown this tick and
                                                         what it hit, in order (kind 0 = a
                                                         building, 1 = a unit of the base;
                                                         World.shield_hits)
                 "lg": [[launcher id, x, y, building id, ...]]   a log launched this tick from
                                                         (x, y) toward the town hall, and the
                                                         buildings it hit in order (World.logs)
                 # town hall 14:
                 "bu": [[hut id, x, y, building id, busy]]   the builders of the armed builder's
                                                         huts (World.builders), in the frames
                                                         where any of them changed: where each
                                                         is, the building he is going to or
                                                         repairing (-1: none), busy 1 = at it
                                                         and repairing; a builder whose hut has
                                                         fallen is gone
                 "rp": [[hut id, building id, hit points]]   repairs this tick (World.repairs)
                 "ff": [[flinger id, x, y]]              flame flinger shots that landed this
                                                         tick (World.flings); each leaves a fire
                                                         (its "fire" in troop_info)
                 "pc": [[x, y, radius, seconds]]         poison clouds the Giga Inferno's blast
                                                         left this tick, and how long each lasts
                 "ea": [titan id, ...]                   electro titans whose aura hit this tick
                 "hc": [[druid id, unit id, ...]]        a druid's heal this tick and the units
                                                         it healed, in chain order
                                                         (World.heal_chains; with a sim that has
                                                         no such list: his patient, then the
                                                         units near the one before whose hit
                                                         points rose)
                 # town hall 15:
                 "tc": [[tower id, x, y]]                spell towers that cast this tick, and
                                                         where the spell is centered
                                                         (World.tower_casts; what it cast is the
                                                         tower's "mode"; a poison tower's cloud
                                                         is also in "pc")
                 "cl": [[building id, frames]]           buildings an invisibility tower hid this
                                                         tick: hidden this many frames from this
                                                         one (unless they show again sooner)
                 "su": [[unit id, building id, ...]]     a battle drill or diggy came up this
                                                         tick, and the defenses it stunned
                                                         (World.stuns)
                 "fb": [[hero id, direction]]            the Dragon Duke's flame blower this tick
                                                         (radians, as "gu"; World.breaths)
                 "fi": [[x, y, radius, seconds]]         fires a firemite left this tick
                 # town hall 16:
                 "rc": [[cannon id, unit id, unit id]]   a ricochet cannon's ball bounced this tick
                                                         from the unit it hit to the second one
                                                         (World.ricochets)
                 "ma": [[tower id, unit id, ...]]        a multi-archer tower's targets, in the
                                                         frames they changed (a row with only the
                                                         id: none now); each volley is in "fd",
                                                         a row per unit an arrow went to
                 "ru": [[witch id, building id, clearing]]   a ruin witch's rubble in the frames it
                                                         changed (-1: none now; clearing 1 = at it)
                 "rx": [[witch id, building id]]         rubble a ruin witch finished clearing this
                                                         tick (its knight is a summons "by" her)
                 "br": [[launcher id, x, y, siege]]      barrels a troop launcher threw this tick
                                                         and where they landed (World.barrels);
                                                         the troops in them are summons "by" it
                                                         (siege, optional: "troop_launcher" or
                                                         "sky_wagon", which kind threw it)
                 "fx": [[fox id, hero id]]               a spirit fox hid itself and its hero this
                                                         tick (-1: no hero; World.fox_cloaks)
                 # town hall 17:
                 "av": [[town hall id, unit id, ...]]    an inferno artillery volley this tick: the
                                                         unit each fireball flies at (one id a
                                                         fireball; one that landed within the tick is
                                                         left out, but for the one at the nearest
                                                         unit; "fd" has a row per unit)
                 "fp": [[x, y, radius, seconds]]         fire pools a fireball left this tick
                 "kb": [[trap id, unit id, ...]]         a giga bomb went off this tick and the
                                                         units it knocked back (World.knockbacks)
                 "mh": [[golem id, x, y]]                a meteor golem threw a meteormite this tick
                                                         and where it landed (World.hurls)
                 "ms": [[golem id, thrown id, stayed id]]   the golem came apart this tick into the
                                                         meteormite it threw and the one where it
                                                         stood (summons "by" it)
                 "mj": [[golem id, walker id, other id]]   two meteormites joined into a meteor golem
                                                         this tick, where the other one stood (a
                                                         summons "by" meteormite, "from" the other)
                 "mw": [[walker id, other id]]           meteormites walking back to their other
                                                         half, every frame they are
                 # town hall 18:
                 "rg": [[tower id, stage]]               a revenge tower moved to this stage this
                                                         tick (its bounces are in "rc", like a
                                                         ricochet cannon's)
                 "zp": [[tower id, unit id, ...]]        a super wizard tower's bolt this tick and
                                                         the units it hit, its target first
                                                         (World.zaps)
                 "gl": [[logger id, x, y, end x, end y, unit id, ...]]   a logger's log this tick:
                                                         where it landed (its target), where it
                                                         stopped rolling, and every unit it hit
                                                         and knocked back (World.guardian_logs)
                 # town hall 19:
                 "sk": [[tower id, unit id, damage]]     a spiky tower answered a hit this tick
                                                         with a spike at that unit (World.spikes)
                }]}

A trap is hidden until something sets it off, so the viewer only shows the
ones a frame has revealed unless asked to show all of them; a hidden building
(the hidden tesla) is treated the same way. Spells never become troops: they
are listed in "spells" and also in "deploys" (marked "spell"), in the order
things were dropped. Troops that did not come from the army (summoned by a
hero, raised by a witch, broken off a golem) are in "summons", not in
"deploys". A freeze shows on defenses as a stun ("bs"), on units as a flag.
An ice golem's freeze as it falls is not a record of its own: its death ("dd"
or "dk") and its "freeze" in "troop_info" say where and how far. Hero banners
are not buildings: they are listed apart, never take damage and stay all
attack long. A Giga Tesla is its town hall's: the town hall row says so
("weapon"); it shoots ("sh", "fd") and burns ("ib") like a multi-mode inferno
tower once awake ("aw"). A tangled building ("og") is hidden from both sides
for a while; it is not one of the hidden buildings of "rv". At town hall 13
the town hall's weapon is the Giga Inferno (the same records, and
"death_slow"). A siege barracks' troops are summons "by" it. Units a recall
spell took back leave the field without dying ("dd" flag 16) and are in the
army again: dropped again, they are new units ("back" in "deploys"). At
town hall 14 a hero's pet is a summons "by" its hero; a druid that turns into
a bear leaves the field (flag 32) and the bear is a summons "by" him. At town
hall 15 a furnace's firemites are summons "by" it; a hero a revive spell
brings back is a new unit listed in "revives", not in "summons" (he counts as
the army's hero again); a building an invisibility spell tower hides ("cl")
is not one of the hidden buildings of "rv". At town hall 16 a ruin witch's
knights and the troops out of a troop launcher's barrels are summons "by"
them, a totem is a summons "by" the totem spell (a unit every defense may go
for), a spirit fox or angry jelly is a pet like any other (its hiding is a
unit's invisible flag). At town hall 17 the inferno artillery is a town hall
weapon awake from the first frame ("aw" in frame 0); its fireballs are shots
in flight ("pj", kind "town_hall"). A sky wagon's barrels are in "br" like a
troop launcher's (tell them apart by the thrower's unit type) and their
troops are summons "by" it; Sneezy's boogers are summons "by" her. A giga
bomb is a trap the attacker sees ("visible"): drawn from the start. A
barrel row ("br") ends with the name of the siege machine that threw it
(troop_launcher or sky_wagon) when the sim says. At town hall 18 the town
hall is no defense: a guardian stands at it (at 19 on the guardian shrine)
from the first frame, one of "defenders" whose home is his post; the
longshot's blast and the smasher's rage as they fall are no records of
their own (their death in "dk" and their "troop_info" say where and how
far), nor is the smasher's rage once the town hall falls (a boosted and
hasted row). At town hall 19 the town hall's own troops come out like
clan castle troops ("defenders", home = the town hall).

The recorder only relies on the long-standing parts of the sim (World.buildings /
troops / time / destruction / stars and the basic Building and Troop fields);
everything else (traps, spells, flying, stun, projectiles, heroes, defenders,
healing, gusts, hidden buildings) is read with a default, so a sim with or
without those features can be recorded.

Two ways to record:

    replay = record_episode(env, agent, seed, label)      # an agent playing the env

    rec = Recorder(world)                                  # or any World you drive yourself
    rec(world)                                             #   frame 0, then once after every world.step()
    replay = rec.replay(label)

    write_viewer([replay, ...], "renders/replay.html")

On disk the viewer page carries each replay packed (`pack_replay`): the same
data with every frame written as its difference from the frame before, which
is two to four times smaller. `unpack_replay` gives the replay back exactly;
the page unpacks when it loads. A replay that is not packed is read as it is.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

from .web import embed_json, inline_shared

VIEWER_TEMPLATE = Path(__file__).parent / "replay_viewer.html"
DATA_PLACEHOLDER = "/*__REPLAY_DATA__*/null"

_FLYING_FLAGS = ("flying", "is_flying", "is_air", "air", "flies")

# Unit row flags ("tr", "df") and death flags ("dd").
FLAG_FLYING, FLAG_BOOSTED, FLAG_SUMMONED = 1, 2, 4
FLAG_HASTED, FLAG_FROZEN, FLAG_POISONED, FLAG_HIDDEN, FLAG_SLOWED, FLAG_TANTRUM = 8, 16, 32, 64, 128, 256
FLAG_UNDER, FLAG_CLONE = 512, 1024
FLAG_SHIELDED, FLAG_IMMUNE = 2048, 4096          # town hall 11: the Grand Warden's life gem and tome
FLAG_VENOM = 8192                                 # town hall 12: poisoned by a headhunter
FLAG_WARDED = 16384                               # town hall 13: an apprentice warden's aura hit points
FLAG_ICED = 32768                                 # town hall 14: in an ice block
FLAG_EGG, FLAG_ANGRY = 65536, 131072              # town hall 15: a phoenix's egg; an angry spell
FLAG_WASHED = 262144                              # town hall 16: a hero an angry jelly sends after defenses
FLAG_BURNING, FLAG_HEROIC = 524288, 1048576       # town hall 17: in a fire pool; under a heroic spell
DEATH_EJECTED, DEATH_EXPLODED, DEATH_VANISHED = 1, 2, 4
DEATH_BROKE = 8                                   # a siege machine broke apart (not lost)
DEATH_RECALLED = 16                               # town hall 13: taken back by a recall spell (not lost)
DEATH_TURNED = 32                                 # town hall 14: a druid turned into a bear (not lost)
DEATH_SPENT = 64                                  # town hall 15: a furnace burnt out (not lost)
DEATH_SPLIT, DEATH_JOINED = 128, 256              # town hall 17: a meteor golem came apart; meteormites joined
# What a seeking shield hit ("rs").
SHIELD_BUILDING, SHIELD_UNIT = 0, 1
# Trap states as stored in "tp".
TRAP_ARMED, TRAP_TRIGGERED, TRAP_SPENT = 0, 1, 2
_TRAP_STATES = {"armed": TRAP_ARMED, "triggered": TRAP_TRIGGERED, "spent": TRAP_SPENT}
# What a healer is doing ("hl"), and who hit whom ("uh").
HEAL_MOVING, HEAL_ON, HEAL_PULSE = 0, 1, 2
HIT_DEFENDER, HIT_TROOP = 0, 1


def _is_building(obj) -> bool:
    """True for sim buildings (as opposed to troops), whatever a target may be."""
    return obj is not None and hasattr(getattr(obj, "stats", None), "category")


def _building_id(obj) -> int:
    return int(obj.id) if _is_building(obj) else -1


def _unit_id(obj) -> int:
    """Id of a unit (a troop or a defender), -1 for anything else."""
    return int(obj.id) if obj is not None and hasattr(obj, "id") and not _is_building(obj) else -1


def _alive(obj) -> bool:
    return bool(getattr(obj, "alive", True))


def _num(obj, name: str, default: float = 0.0) -> float:
    try:
        return float(getattr(obj, name, default))
    except (TypeError, ValueError):
        return default


def _r2(v) -> float:
    """A position rounded for the replay, as a plain float (the sim's can be numpy scalars)."""
    return round(float(v), 2)


def _hp_fraction(obj) -> float:
    full = _num(obj.stats, "hp", 0.0)
    return round(max(0.0, min(1.0, obj.hp / full)), 3) if full > 0 else float(obj.hp > 0)


def _flying(stats) -> bool:
    return any(bool(getattr(stats, k, False)) for k in _FLYING_FLAGS)


def _troop_flies(t) -> bool:
    """Per troop when the sim says so, otherwise whatever its type does."""
    own = getattr(t, "flying", None)
    return bool(own) if own is not None else _flying(t.stats)


def _unit_flags(t, tick: int | None = None) -> int:
    """Row flags of a unit. `tick` is the last tick the sim played (for the
    states it keeps as "until tick n": a freeze, invisibility)."""
    flags = FLAG_FLYING if _troop_flies(t) else 0
    if _num(t, "damage_mult", 1.0) > 1.0 or _num(t, "speed_add") > 0.0:
        flags |= FLAG_BOOSTED
    if getattr(t, "summoned", False):
        flags |= FLAG_SUMMONED
    if _num(t, "haste_add") > 0.0:
        flags |= FLAG_HASTED
    if _num(t, "poison_dps") > 0.0:
        flags |= FLAG_POISONED
    if _num(t, "chill") > 0.0:
        flags |= FLAG_SLOWED
    if _num(t, "clone_until") > 0:
        flags |= FLAG_CLONE
    egg = _num(t, "egg") > 0
    if egg:
        # A phoenix not hatched (1; 2: its hero is back, unhurt for a while):
        # it rides with its hero, nothing can see or hurt it (not underground).
        flags |= FLAG_EGG
    under = bool(getattr(t, "under", False)) and not egg
    if under:
        flags |= FLAG_UNDER          # out of reach the way an invisible unit is, but not invisible
    if _num(t, "shield") > 0.0:
        flags |= FLAG_SHIELDED
    if _num(t, "ward") > 0.0:
        flags |= FLAG_WARDED
    if tick is not None:
        # "Until tick n" states; 0 = never set (the first frame is recorded at tick -1).
        tick = max(tick, 0)
        if _num(t, "frozen") > tick:
            flags |= FLAG_FROZEN
        if _num(t, "angry_until") > tick:
            flags |= FLAG_ANGRY
        if _num(t, "cloak") > tick and not under and not egg:
            flags |= FLAG_HIDDEN
        if _num(t, "immune") > tick:
            flags |= FLAG_IMMUNE
        if _num(t, "block_until") > tick:
            # An ice block also freezes the units in it; a heroic spell's
            # damage cut does not (town hall 17).
            flags |= FLAG_ICED if _num(t, "frozen") > tick else FLAG_HEROIC
        if _num(t, "heroic_until") > tick:
            flags |= FLAG_HEROIC
        if _num(t, "burn") > 0.0:
            flags |= FLAG_BURNING
        if _num(t, "washed_until") > tick:
            flags |= FLAG_WASHED
    return flags


def _burnt_out(t, tick: int) -> bool:
    """A furnace (it lets units out over its lifetime and is no siege machine)
    whose time ran out on this tick, rather than one that was destroyed."""
    st = t.stats
    life = _num(st, "lifetime")
    if life <= 0 or not getattr(st, "spawns", None) or getattr(st, "siege", False) is True:
        return False
    start = getattr(t, "summon_tick", None)
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        return False
    return (tick - start + 1) * _tick_seconds() >= life - 1e-6


def _heals_in_range(st) -> bool:
    """A druid or a unicorn: it heals whoever is within its range (the sim
    does not mark it as close the way it does a healer)."""
    return _num(st, "heal_chain") > 0 or getattr(st, "pet_rule", "") == "heal_hero"


def _last_tick(w) -> int:
    """The tick the sim played last (its own counter when it has one)."""
    tick = getattr(w, "_tick", None)
    if isinstance(tick, int) and not isinstance(tick, bool):
        return tick - 1
    return int(round(_num(w, "time") * 10)) - 1


def _alone(u, flyers) -> bool:
    """A baby dragon (or the Dragon Duke, his rampage) with no other flying unit
    of his side within his tantrum radius (his own pet and an egg do not count)."""
    r2 = _num(u.stats, "tantrum_radius") ** 2
    return not any(o is not u and getattr(o, "owner", None) is not u and _num(o, "egg") <= 0
                   and (o.x - u.x) ** 2 + (o.y - u.y) ** 2 <= r2 for o in flyers)


def _orbs(w) -> list:
    """Dark orbs in flight, [x, y, dx, dy]. The sim keeps them in a private
    list of [x, y, dx, dy, tiles left, ability, hit]: read with care."""
    out = []
    for orb in getattr(w, "_orbs", None) or ():
        try:
            out.append([_r2(orb[0]), _r2(orb[1]), round(float(orb[2]), 3), round(float(orb[3]), 3)])
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _hit_now(unit, w) -> bool:
    """Did this unit land a hit (or a healing pulse) on this tick? The sim
    keeps the tick of a unit's last hit; without that, the cooldown is back
    at exactly attack_speed on the tick something attacks."""
    if w.time <= 0:
        return False
    hit = getattr(unit, "hit_tick", None)
    tick = getattr(w, "_tick", None)
    if isinstance(hit, int) and isinstance(tick, int) and not isinstance(hit, bool):
        return hit == tick - 1
    speed = _num(unit.stats, "attack_speed")
    return speed > 0 and getattr(unit, "cooldown", None) == speed


def _inferno_heat(b, w) -> int:
    """The beam of an inferno tower this tick: 0 winding up (or not hitting
    yet), else the damage step of a single beam (1..3; a multi-mode beam is 1)."""
    if _num(b, "windup") > 0:
        return 0
    st = b.stats
    if getattr(st, "multi", False):
        return 1
    start = _num(b, "ramp_at", -1.0)
    if start < 0:
        return 0
    times = tuple(getattr(st, "ramp_times", ()) or ())
    on = _num(w, "time") - _tick_seconds() - start + 1e-6
    return 1 + sum(1 for t in times[:2] if on >= float(t))


def _is_eagle(b) -> bool:
    """An eagle artillery: it sleeps until enough of the army is down, then fires bursts."""
    return bool(getattr(b, "eagle", False)) or _num(b.stats, "burst") > 0


def _eagle_awake(b, w) -> bool:
    """Has this eagle artillery woken up? The sim counts what was put down
    (privately); without that count, an eagle that has shot is awake."""
    weight = _deployed_weight(w)
    if weight is not None:
        return weight >= _num(b.stats, "activation")
    return getattr(b, "aim", None) is not None or _num(b, "shells") > 0


def _deployed_weight(w) -> int | None:
    """What the eagle artillery counts (World.deployed_weight), None when the
    sim does not say."""
    for name in ("deployed_weight", "_deployed_weight"):
        weight = getattr(w, name, None)
        if isinstance(weight, (int, float)) and not isinstance(weight, bool):
            return int(weight)
    return None


def _has_weapon(b) -> bool:
    """A town hall with a weapon (the Giga Tesla): a defense once it is awake."""
    return bool(getattr(b, "weapon", False))


def _shoots(b) -> bool:
    """Is this building a defense right now (a Giga Tesla only once awake)?"""
    return bool(getattr(b.stats, "is_defense", False)) or (_has_weapon(b) and bool(getattr(b, "awake", False)))


@functools.cache
def _tick_seconds() -> float:
    try:
        from . import world as world_module

        return float(world_module.TICK)
    except Exception:
        return 0.1


def _trap_state(trap) -> int:
    state = getattr(trap, "state", None)
    if state in _TRAP_STATES:
        return _TRAP_STATES[state]
    if isinstance(state, int) and not isinstance(state, bool) and 0 <= state <= 2:
        return state
    return TRAP_ARMED if getattr(trap, "armed", True) else TRAP_SPENT


def _trap_rest(trap) -> tuple[float, float]:
    """Where a trap sits until it is set off: the middle of its footprint
    (a giant bomb covers 2x2 tiles, so that is not always x + 0.5)."""
    half = (_num(getattr(trap, "stats", None), "size", 1.0) or 1.0) / 2
    return _r2(_num(trap, "cx", _num(trap, "x") + half)), _r2(_num(trap, "cy", _num(trap, "y") + half))


def _traps(w) -> list:
    traps = getattr(w, "traps", None)
    return list(traps) if traps else []


def _spell_info(name: str, level: int = 1) -> dict | None:
    """What the data files say about a spell, or None if `name` is not one."""
    try:
        from . import stats

        if not stats.is_spell(name):
            return None
        sp = stats.spell(name, level)
    except Exception:
        return None
    info = {"radius": _num(sp, "radius"), "housing": _num(sp, "housing", 1.0),
            "stun": _num(sp, "stun"), "damage": _num(sp, "damage"), "level": int(_num(sp, "level", level))}
    effect = getattr(sp, "effect", None)
    if isinstance(effect, str) and effect:
        info["effect"] = effect
    summons = getattr(sp, "summons", "")
    if isinstance(summons, str) and summons:
        info["summons"] = summons
    if _num(sp, "duration") > 0:
        info["duration"] = round(_num(sp, "duration"), 2)
        info["interval"] = round(_num(sp, "pulse_interval"), 3)
    elif _num(sp, "grow_time") > 0:
        info["duration"] = round(_num(sp, "grow_time"), 2)     # an overgrowth: how long buildings stay tangled
    elif _num(sp, "block_time") > 0:
        info["duration"] = round(_num(sp, "block_time"), 2)    # an ice block: how long the units in it stand still
    if _num(sp, "reduction") > 0:
        info["reduction"] = round(_num(sp, "reduction"), 3)
    if _num(sp, "revive_share") > 0:
        info["share"] = round(_num(sp, "revive_share"), 3)       # a revive spell
    if _num(sp, "anger_time") > 0:
        info["anger"] = _num(sp, "anger_time")                    # an angry spell
    if _num(sp, "landing_stun") > 0:
        info["landing_stun"] = _num(sp, "landing_stun")           # a totem spell
    if _num(sp, "hero_time") > 0:
        info["duration"] = round(_num(sp, "hero_time"), 2)        # a heroic spell
        info["speed"] = _num(sp, "speed_add")
    return info


def _garrison(b) -> list:
    """[[troop, level]] of the defending troops still inside a building."""
    out = []
    for st in getattr(b, "garrison", None) or ():
        name = getattr(st, "name", None)
        if name:
            out.append([str(name), int(_num(st, "level", 1))])
    return out


@functools.cache
def _stage_rows(name: str, level: int, n: int) -> tuple:
    """[range, seconds between shots, damage a shot, units a shot hits, bounce
    reach, share a bounce loses] of each of a revenge tower's stages."""
    from . import stats

    out = []
    for k in range(1, n + 1):
        try:
            sk = stats.building(name, level, f"stage_{k}")
        except Exception:
            return ()
        out.append((_num(sk, "range"), _num(sk, "attack_speed"), round(_num(sk, "damage_per_hit"), 2),
                    max(1, int(_num(sk, "chain_targets"))), _num(sk, "chain_distance"), round(_num(sk, "chain_decay"), 3)))
    return tuple(out)


def _revenge_stages(st) -> dict:
    """A revenge tower's static row keys (its stats may be a later stage's by
    the end of the attack, so every stage is read from the data)."""
    stage_at = [int(v) for v in getattr(st, "stage_at", ())]
    out = {"stage_at": stage_at}
    rows = _stage_rows(str(st.name), int(_num(st, "level", 1)), len(stage_at))
    if rows:
        out["stages"] = [list(r) for r in rows]
        out["range"] = rows[0][0]           # the reach it will have (it has none before its first stage)
    return out


def _initial(w) -> dict:
    """What a replay has to remember from before the attack, because the
    attack changes it: which buildings are hidden and who waits in the castles."""
    hidden, garrison, hall = set(), {}, {}
    for b in w.buildings:
        if getattr(b, "hidden", False):
            hidden.add(b.id)
        inside = _garrison(b)
        if inside:
            garrison[b.id] = inside
            if getattr(b.stats, "hall_troops", ()):
                # Town hall 19: the troops it holds, and how many come out at a time.
                group = getattr(b, "release_group", 1)
                hall[b.id] = [inside[0][0], len(inside), int(group) if isinstance(group, int) else 1]
    return {"hidden": hidden, "garrison": garrison, "hall": hall}


def _static(w, troop_types: list[str] | None = None, troop_info: dict | None = None,
            initial: dict | None = None) -> dict:
    from . import world as world_module

    if troop_types is None:
        troop_types = _env_troop_types()
    if initial is None:
        initial = _initial(w)

    buildings = []
    for b in w.buildings:
        st = b.stats
        row = {
            "id": b.id, "name": st.name, "category": getattr(st, "category", "other"),
            "x": b.x, "y": b.y, "size": int(getattr(st, "size", 1)),
            "level": int(getattr(st, "level", 1)),
            "range": _num(st, "range"), "min_range": _num(st, "min_range"),
            "splash": _num(st, "splash_radius"),
            "air": bool(getattr(st, "hits_air", False)), "ground": bool(getattr(st, "hits_ground", True)),
        }
        # Only on the buildings they mean something for.
        if b.id in initial["hidden"]:
            row["hidden"] = True
        if _num(st, "trigger_radius") > 0:
            row["trigger_radius"] = _num(st, "trigger_radius")
        if _num(st, "push") > 0:
            row.update(facing=round(_num(b, "facing"), 4), cone=_num(st, "cone"),
                       gust_arc=_num(st, "gust_arc"), push=_num(st, "push"))
        if b.id in initial["garrison"]:
            row["garrison"] = initial["garrison"][b.id]
        stages = tuple(getattr(st, "stage_at", ()) or ())
        mode = getattr(st, "mode", "")
        if isinstance(mode, str) and mode and not stages:      # a revenge tower's stage is no mode
            row["mode"] = mode
        if getattr(st, "ramp", False):
            times = [float(t) for t in (getattr(st, "ramp_times", ()) or ())]
            if times:
                row["ramp_times"] = times
        if getattr(st, "multi", False) and _num(st, "max_targets") > 0:
            row["max_targets"] = int(_num(st, "max_targets"))
        if _num(st, "death_damage") > 0 and _num(st, "death_radius") > 0:
            row.update(death_radius=_num(st, "death_radius"), death_delay=_num(st, "death_delay"))
        if _num(st, "slots") > 0:
            row["slots"] = int(_num(st, "slots"))
        if _is_eagle(b):
            row.update(activation=int(_num(st, "activation")), burst=int(_num(st, "burst")),
                       shock_radius=_num(st, "shock_radius"))
        if _has_weapon(b):
            row["weapon"] = True
            if _num(st, "wake_at") > 0:
                row["wake_at"] = int(_num(st, "wake_at"))
        if _num(st, "death_slow") > 0:
            row.update(death_slow=_num(st, "death_slow"), death_slow_time=_num(st, "death_slow_time"))
        if _num(st, "scatter_cone") > 0:
            row["scatter"] = [_num(st, "scatter_cone"), _num(st, "scatter_inner"), _num(st, "scatter_outer")]
        if _num(st, "death_poison") > 0:
            row["death_poison"] = _num(st, "death_poison")
        if _num(st, "repair") > 0:
            row.update(repair=_num(st, "repair"), repair_range=_num(st, "repair_range"),
                       repair_speed=_num(st, "repair_speed"))
        # Town hall 15.
        if _num(st, "bonus_percent") > 0:
            row["bonus"] = _num(st, "bonus_percent")
        if getattr(st, "tower", False) is True:
            row.update(tower=True, spell_radius=_num(st, "spell_radius"), spell_time=_num(st, "duration"),
                       recharge=_num(st, "recharge"))
            if _num(st, "dwell") > 0:
                row["dwell"] = _num(st, "dwell")
            if _num(st, "boost") > 0:
                row["boost"] = round(_num(st, "boost"), 3)
            if _num(st, "poison_dps") > 0:
                row.update(poison_dps=_num(st, "poison_dps"), poison_slow=round(_num(st, "poison_slow"), 3))
        # Town hall 16.
        if _num(st, "chain_targets") > 1 and getattr(st, "chain_flat", False) is True:
            # Town hall 18: a super wizard tower's bolt.
            row["zap"] = [int(_num(st, "chain_targets")), _num(st, "chain_distance"), round(_num(st, "chain_decay"), 3)]
        elif _num(st, "chain_targets") > 1 and not stages:
            row["ricochet"] = [int(_num(st, "chain_targets")), _num(st, "chain_distance"), round(_num(st, "chain_decay"), 3)]
        if _num(st, "archers") > 0:
            row["archers"] = int(_num(st, "archers"))
        # Town hall 17.
        if getattr(st, "artillery", False) is True:
            row.update(artillery=True, max_targets=int(_num(st, "max_targets")),
                       fire=[_num(st, "fire_radius"), _num(st, "fire_time"), _num(st, "fire_dps"), _num(st, "fire_ramp")])
        if _num(st, "burst_shots") > 0:
            row["bursts"] = [int(_num(st, "burst_shots")), _num(st, "attack_speed"), _num(st, "burst_pause")]
        if _num(st, "arc") > 0:
            row.update(facing=round(_num(b, "facing"), 4), arc=_num(st, "arc"),
                       line=[int(_num(st, "line_targets")), _num(st, "line_width")])
        # Town hall 18.
        guardian = getattr(b, "guardian", None)
        if isinstance(guardian, str) and guardian:
            row["guardian"] = guardian
        if stages:
            row.update(_revenge_stages(st))
        # Town hall 19.
        if b.id in initial.get("hall", {}):
            row["hall_troops"] = initial["hall"][b.id]
        if _num(st, "retaliate") > 0:
            row["spikes"] = [round(_num(st, "retaliate"), 3), _num(st, "spin_up")]
        if getattr(st, "scatter_both", False) is True:
            row["scatter_both"] = True
        buildings.append(row)
    # Hero banners: who stands at each (a defending hero's home is his banner).
    posted = {}
    for d in getattr(w, "defenders", None) or ():
        home = getattr(d, "home", None)
        if home is not None and _is_building(home) and int(home.id) < 0:
            posted.setdefault(int(home.id), str(d.stats.name))
    banners = []
    for b in getattr(w, "banners", None) or ():
        try:
            row = {"id": int(b.id), "name": str(b.stats.name), "x": int(b.x), "y": int(b.y),
                   "size": int(getattr(b.stats, "size", 2))}
        except (AttributeError, TypeError, ValueError):
            continue
        if row["id"] in posted:
            row["hero"] = posted[row["id"]]
        banners.append(row)
    traps = []
    for i, trap in enumerate(_traps(w)):
        st = trap.stats
        row = {
            "id": i, "name": st.name, "x": int(trap.x), "y": int(trap.y),
            "level": int(getattr(st, "level", 1)),
            "trigger_radius": _num(st, "trigger_radius"), "splash": _num(st, "splash_radius"),
            "delay": _num(st, "delay"), "speed": _num(st, "speed"),
            "air": bool(getattr(st, "hits_air", False)), "ground": bool(getattr(st, "hits_ground", True)),
        }
        if int(_num(st, "size", 1)) != 1:
            row["size"] = int(_num(st, "size", 1))
        if _num(st, "min_housing") > 0:
            row["min_housing"] = int(_num(st, "min_housing"))
        if _num(st, "spawned") > 0:
            row["spawned"] = int(_num(st, "spawned"))
            row["mode"] = "air" if getattr(trap, "air", False) else "ground"
        if _num(st, "duration") > 0:
            row.update(duration=_num(st, "duration"), pull=_num(st, "pull"))
        if getattr(st, "visible", False) is True:
            row["visible"] = True                     # a giga bomb (town hall 17): the attacker sees it
        if _num(st, "group_housing") > 0:
            row["group_housing"] = int(_num(st, "group_housing"))
        if _num(st, "knockback") > 0:
            row.update(knockback=_num(st, "knockback"), damage=_num(st, "damage"))
        traps.append(row)
    army = getattr(w, "army_total", None)
    if not isinstance(army, dict):
        # Fall back to what was actually deployed.
        army = {}
        for t in w.troops:
            army[t.stats.name] = army.get(t.stats.name, 0) + 1
    levels = getattr(w, "troop_levels", None)
    levels = levels if isinstance(levels, dict) else {}
    spell_info = {}
    for name in army:
        info = _spell_info(str(name), levels.get(name, 1))
        if info is not None:
            spell_info[str(name)] = info
    out = {
        "map_size": world_module.MAP_SIZE,
        "tick": world_module.TICK,
        "troop_types": list(troop_types),
        "troop_info": troop_info or {},
        "spell_info": spell_info,
        "buildings": buildings,
        "traps": traps,
        "army": {str(k): int(v) for k, v in army.items()},
    }
    ring = getattr(world_module, "RING", 0)
    if isinstance(ring, int) and ring > 0:
        out["ring"] = ring
    if banners:
        out["banners"] = banners
    modes = getattr(w, "hero_modes", None)
    if isinstance(modes, dict) and modes:
        out["hero_modes"] = {str(k): str(v) for k, v in modes.items()}
    castle = []
    for st in getattr(w, "castle_troops", None) or ():
        name = getattr(st, "name", None)
        if isinstance(name, str):
            castle.append([name, int(_num(st, "level", 1))])
    if castle:
        out["castle_troops"] = castle
    return out


def _footprint_d2(b, x: float, y: float) -> float:
    """Squared distance from a point to a building's footprint (0 inside)."""
    size = int(getattr(b.stats, "size", 1))
    dx = max(b.x - x, 0.0, x - (b.x + size))
    dy = max(b.y - y, 0.0, y - (b.y + size))
    return dx * dx + dy * dy


def _projectile_start(p) -> list[float]:
    """Where a shot was fired from, if the sim object says so ([] otherwise)."""
    src = getattr(p, "source", None)
    if src is not None and hasattr(src, "cx") and hasattr(src, "cy"):
        return [_r2(src.cx), _r2(src.cy)]
    for kx, ky in (("start_x", "start_y"), ("source_x", "source_y"), ("sx", "sy"), ("x0", "y0")):
        if hasattr(p, kx) and hasattr(p, ky):
            return [_r2(_num(p, kx)), _r2(_num(p, ky))]
    return []


@functools.cache
def _shield_targets(name: str) -> int:
    """How many targets a hero's seeking shield hits (0: he has none)."""
    try:
        from . import stats

        return int(getattr(stats.hero_ability(name), "shield_targets", 0) or 0)
    except Exception:
        return 0


@functools.cache
def _hero_gear(name: str, level: int = 1, th: int | None = None, gear: tuple = ()) -> dict:
    """What a hero's town hall 15 equipment adds to his troop_info: the flame
    blower's cone [reach, degrees, damage] and the fire heart's blast [radius,
    damage] and healing ({} when he has neither)."""
    try:
        from . import stats

        ab = stats.hero_ability(name, level, th, gear)
    except Exception:
        try:
            from . import stats

            ab = stats.hero_ability(name)
        except Exception:
            return {}
    out = {}
    if _num(ab, "cone_damage") > 0:
        out["cone"] = [_num(ab, "cone_radius"), _num(ab, "cone_angle"), _num(ab, "cone_damage")]
    if _num(ab, "defeat_damage") > 0:
        out["heart"] = [_num(ab, "defeat_radius"), _num(ab, "defeat_damage")]
    if _num(ab, "self_heal") > 0:
        out["mend"] = _num(ab, "self_heal")
    return out


@functools.cache
def _hero_summons(name: str) -> str:
    """What a hero's ability brings in ("" when the stats cannot tell)."""
    try:
        from . import stats

        return str(getattr(stats.hero_ability(name), "summons", "") or "")
    except Exception:
        return ""


class Recorder:
    """Call it with the world once per tick; it collects the frames of a replay."""

    def __init__(self, w, troop_types: list[str] | None = None):
        self.w = w
        self.frames: list[dict] = []
        self.deploys: list[dict] = []
        self.spells: list[dict] = []
        self.abilities: list[dict] = []     # hero abilities going off
        self.summons: list[dict] = []       # troops those abilities brought in
        self.defenders: list[dict] = []     # the base's own units, as they come out
        # Type names by index. Starts from the env's list (so indices match
        # older replays) and grows when the sim fields a troop it did not list.
        self.troop_types: list[str] = list(_env_troop_types() if troop_types is None else troop_types)
        self.troop_info: dict[str, dict] = {}
        self._hp: dict[int, float] = {}
        self._n_troops = 0
        self._n_spells = 0
        self._n_abilities = 0
        self._ab_before = 0                 # abilities read before the last frame
        self._n_defenders = 0
        self._n_gusts = 0
        self._exploded: set[int] = set()
        self._spawned: set[int] = set()     # troops that came out of another (a golem's golemites)
        self._dead: set[int] = set()
        self._dead_defenders: set[int] = set()
        self._trap: dict[int, tuple] = {}
        self._cooldown: dict[int, float] = {}   # defense id -> its cooldown at the last frame
        # Taken now: by the end of the attack the castles are empty and the
        # hidden buildings have shown themselves.
        self._initial = _initial(w)
        self._still_hidden = {b.id: b for b in w.buildings if b.id in self._initial["hidden"]}
        # Shots in flight: id(sim object) -> (our id, the object). Holding the
        # object keeps its id() from being reused while it is listed.
        self._shots: dict[int, tuple[int, object]] = {}
        self._next_shot = 0
        self.has_projectiles = False
        # Town hall 11.
        self._eagles = [b for b in w.buildings if _is_eagle(b)]
        self._awake: set[int] = set()          # eagle artilleries (and Giga Teslas) that have woken up
        self._iced: dict[int, int] = {}        # defense id -> last tick an ice golem's slow lasts
        self._n_chains = 0                     # World.chain_hits read so far
        self._n_bolts = 0                      # World.death_bolts read so far
        self._weight = None                    # World.deployed_weight in the last frame
        # Town hall 12.
        self._teslas = [b for b in w.buildings if _has_weapon(b)]
        self._tangled: dict[int, int] = {}     # building id -> tick its overgrowth ends (as last recorded)
        self._overgrowths = _num(w, "overgrowths", 0.0)
        self._grow_cast = False                # an overgrowth spell was cast since the last frame
        self._venom: dict[int, int] = {}       # defender id -> last tick a headhunter's poison lasts
        self._castle_seen: dict[str, int] = {} # the attacker's clan castle troops seen, by name
        self._n_breaks = 0                     # World.siege_breaks read so far
        # Town hall 13.
        left = getattr(w, "army_left", None)
        self._left = dict(left) if isinstance(left, dict) else None   # World.army_left at the last frame
        self._n_recalls = 0                    # World.recalls read so far
        self._n_shields = 0                    # World.shield_hits read so far
        self._n_logs = 0                       # World.logs read so far
        self._recalled: set[int] = set()       # units a recall spell took back
        self._waiting: dict[str, list] = {}    # name -> hit point fractions of the recalled ones not dropped again
        self._recall_queue: list[list] = []    # units each recall spell took back, for its "spells" entry
        self._hp_kept: dict[int, float] = {}   # troop id -> hit point fraction in its last row
        # Town hall 14.
        self._n_transforms = 0                 # World.transforms read so far
        self._turned: dict[int, int] = {}      # bear id -> the druid it was
        self._turned_from: set[int] = set()    # druids that turned into a bear
        self._n_repairs = 0                    # World.repairs read so far
        self._n_flings = 0                     # World.flings read so far
        self._builders = None                  # the "bu" rows last written
        self._clouds: dict[int, object] = {}   # id() of a poison cloud already recorded -> the cloud
        self._titans: dict[int, int] = {}      # electro titan id -> her aura_tick at the last frame
        self._n_heals = 0                      # World.heal_chains read so far
        # Town hall 15.
        self.revives: list[dict] = []          # heroes brought back (a revive spell, a phoenix)
        self._n_revives = 0                    # World.revives read so far
        self._n_casts = 0                      # World.tower_casts read so far
        self._n_stuns = 0                      # World.stuns read so far
        self._n_breaths = 0                    # World.breaths read so far
        self._cloakings = _num(w, "cloakings", 0.0)
        self._cloaked: dict[int, int] = {}     # building id -> tick its cloak ends (as last recorded)
        self._fires: dict[int, object] = {}    # id() of a fire already seen -> the fire
        self._raised: list[str] = []           # heroes a revive spell brought back, not yet seen as units
        # Town hall 16.
        self._n_ricochets = 0                  # World.ricochets read so far
        self._n_knights = 0                    # World.knights read so far
        self._knight_of: dict[int, int] = {}   # knight id -> the ruin witch who raised it
        self._n_barrels = 0                    # World.barrels read so far
        self._barrels: list[list] = []         # [launcher id, x, y] of the barrels thrown since the last frame
        self._n_foxes = 0                      # World.fox_cloaks read so far
        self._volleys: dict[int, tuple] = {}   # multi-archer tower id -> its targets in the last "ma" row
        self._witches: dict[int, tuple] = {}   # ruin witch id -> (rubble id, clearing, knights) last recorded
        # Town hall 17.
        self._shells: dict[int, int] = {}      # defense id -> shots left in its burst at the last frame
        self._n_hurls = 0                      # World.hurls read so far
        self._n_knockbacks = 0                 # World.knockbacks read so far
        self._pools: dict[int, object] = {}    # id() of a fire pool already recorded -> the pool
        self._split: set[int] = set()          # meteor golems that came apart
        self._joined: set[int] = set()         # meteormites that joined back into a golem
        self._meteor_rows: tuple[list, list] = ([], [])   # this frame's "ms" and "mj" rows
        # Town hall 18 and 19.
        self._stages: dict[int, int] = {b.id: int(_num(b, "stage")) for b in w.buildings
                                        if getattr(b.stats, "stage_at", ()) and _num(b, "stage", -1) >= 0}
        self._n_zaps = 0                       # World.zaps read so far
        self._n_glogs = 0                      # World.guardian_logs read so far
        self._n_spikes = 0                     # World.spikes read so far
        self._spiky = [b for b in w.buildings if _num(b.stats, "retaliate") > 0]
        self._pos: dict[int, tuple] = {}       # attacking unit id -> (x, y) in the last frame

    def _type_index(self, t) -> int:
        name = t.stats.name
        if name not in self.troop_types:
            self.troop_types.append(name)
        if name not in self.troop_info:
            st = t.stats
            dies_with_a_bang = _num(st, "death_damage") > 0
            info = {
                "flying": _flying(st), "range": _num(st, "range"), "housing": _num(st, "housing", 1.0),
                "splash": _num(st, "splash_radius"),
                "death_radius": _num(st, "death_radius") if dies_with_a_bang else 0.0,
                "suicide": bool(getattr(st, "suicide", False)),
            }
            if getattr(st, "hero", False):
                info["hero"] = True
            if _num(st, "heal") > 0:
                info["heal"] = round(_num(st, "heal"), 1)
                info["heal_radius"] = _num(st, "splash_radius")
            if getattr(st, "jumps", False):
                info["jumps"] = True
            for key, attr in (("splits_into", "splits_into"), ("summons", "summons")):
                value = getattr(st, attr, "")
                if isinstance(value, str) and value:
                    info[key] = value
            if _num(st, "tantrum_radius") > 0:
                info["tantrum"] = _num(st, "tantrum_radius")
            if _num(st, "bounce") > 0:
                info["bounce"] = _num(st, "bounce")
            if getattr(st, "burrows", False):
                info["burrows"] = True
            # Town hall 11: only on the units they apply to.
            if _num(st, "chain_targets") > 1:
                info.update(chain=int(_num(st, "chain_targets")), chain_distance=_num(st, "chain_distance"))
                self._chainers = True
            if _num(st, "strikes") > 0:
                info.update(strikes=int(_num(st, "strikes")), strike_radius=_num(st, "strike_radius"))
            if _num(st, "slow") > 0:
                info["slow"] = round(_num(st, "slow"), 3)
            for key, radius in (("freeze", "freeze_radius"), ("freeze_defense", "freeze_radius_defense")):
                if _num(st, key) > 0:
                    info[key], info[radius] = _num(st, key), _num(st, radius)
            for key, attr in (("cloak", "deploy_cloak"), ("pierce", "pierce")):
                if _num(st, attr) > 0:
                    info[key] = _num(st, attr)
            super_of = getattr(st, "super_of", "")
            if isinstance(super_of, str) and super_of:
                info["super_of"] = super_of
            if getattr(st, "support", False) is True:
                info["support"] = True
                if _num(st, "aura_radius") > 0:
                    info["aura"] = _num(st, "aura_radius")
            # Town hall 12: only on the units they apply to.
            if getattr(st, "siege", False) is True:
                info["siege"] = True
                if getattr(st, "targets", "") == "town_hall":
                    info["goal"] = "town_hall"
            if _num(st, "slam_radius") > 0:
                info["slam"] = _num(st, "slam_radius")
            if _num(st, "mites") > 0:
                info["mites"] = int(_num(st, "mites"))
            if getattr(st, "targets", "") == "heroes":
                info["hunts"] = True
            if _num(st, "poison_dps") > 0:
                info["poison"] = round(_num(st, "poison_dps"), 1)
            # Town hall 13: only on the units they apply to.
            if _num(st, "aura_hp") > 0:
                info["ward"] = _num(st, "aura_hp")
            spawns = []
            for item in getattr(st, "spawns", None) or ():
                try:
                    spawns.append([str(item[0]), int(item[1])])
                except (TypeError, ValueError, IndexError):
                    continue
            if spawns:
                info.update(spawns=spawns, lifetime=_num(st, "lifetime"))
            if _num(st, "log_range") > 0:
                info.update(logs=_num(st, "log_range"), log_hits=int(_num(st, "log_hits")))
            if getattr(st, "fights_units", False) is True:
                info["fights"] = True
            if getattr(st, "hero", False) and _shield_targets(str(name)) > 0:
                info["shield"] = _shield_targets(str(name))
            # Town hall 14: only on the units they apply to.
            if getattr(st, "pet", False) is True:
                info["pet"] = str(getattr(st, "pet_rule", "") or "near")
                if _num(st, "pet_radius") > 0:
                    info["pet_radius"] = _num(st, "pet_radius")
            if _num(st, "rage_time") > 0:
                info["rage"] = _num(st, "rage_time")
            if _num(st, "aura_damage") > 0:
                info.update(aura=_num(st, "aura_radius"), aura_hits=round(_num(st, "aura_damage"), 1),
                            aura_every=_num(st, "aura_speed"))
            if _num(st, "heal_chain") > 0:
                info.update(heal_chain=int(_num(st, "heal_chain")), heal_bounce=_num(st, "heal_bounce"))
            turns = getattr(st, "transforms_into", "")
            if isinstance(turns, str) and turns:
                info.update(turns_into=turns, turns_after=_num(st, "transform_after"))
            if _num(st, "fire_time") > 0:
                # A flame flinger (its shots in bursts) or a firemite (the fire where it lands).
                info["fire"] = [_num(st, "fire_radius"), _num(st, "fire_time"), round(_num(st, "fire_dps"), 1)]
                if int(_num(st, "burst")) > 0:
                    info.update(burst=int(_num(st, "burst")), burst_gap=_num(st, "burst_gap"))
            # Town hall 15: only on the units they apply to.
            if _num(st, "wall_hit") > 0:
                info.update(wall_hit=_num(st, "wall_hit"), wall_speed=_num(st, "wall_speed"))
            if _num(st, "stun_time") > 0:
                info.update(stun=_num(st, "stun_time"), stun_radius=_num(st, "stun_radius"))
            if _num(st, "wall_break_radius") > 0:
                info["wall_break"] = _num(st, "wall_break_radius")
            if _num(st, "revive_time") > 0:
                info["revive"] = _num(st, "revive_time")
            # Town hall 16: only on the units they apply to.
            rubble = getattr(st, "rubble_summons", "")
            if isinstance(rubble, str) and rubble:
                info.update(rubble=rubble, clear=_num(st, "vacuum_time"), rise=_num(st, "summon_delay"),
                            knights=int(_num(st, "summon_max")))
            barrel = []
            for item in getattr(st, "barrel", None) or ():
                try:
                    barrel.append([str(item[0]), int(item[1])])
                except (TypeError, ValueError, IndexError):
                    continue
            if barrel:
                info.update(barrel=barrel, barrels=int(_num(st, "barrels")), lifetime=_num(st, "lifetime"),
                            group=_num(st, "group_radius"))
            if getattr(st, "decoy", False) is True:
                info["decoy"] = True
            if _num(st, "invisible") > 0:
                info["hides"] = [_num(st, "invisible"), _num(st, "invisible_every")]
            if _num(st, "brainwash") > 0:
                info["wash"] = _num(st, "brainwash")
            # Town hall 17: only on the units they apply to.
            hurls = getattr(st, "hurls", "")
            if isinstance(hurls, str) and hurls:
                info.update(hurls=hurls, rejoin=[_num(st, "rejoin_radius"), _num(st, "rejoin_shield")])
            wagon = []
            for item in getattr(st, "wagon", None) or ():
                try:
                    wagon.append([str(item[0]), int(item[1]), int(item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            if wagon:
                info.update(wagon=wagon, throws=int(_num(st, "throws")))
            boogers = getattr(st, "boogers", "")
            if isinstance(boogers, str) and boogers:
                info.update(boogers=boogers, booger_every=_num(st, "booger_every"),
                            booger_max=int(_num(st, "booger_max")), keep_away=_num(st, "keep_away"))
            # Town hall 18: only on the units they apply to.
            if getattr(st, "guardian", False) is True:
                info.update(guardian=True, patrol=_num(st, "patrol_radius"))
            if 0 < _num(st, "poison_share", 1.0) < 1:
                info["poison_share"] = round(_num(st, "poison_share"), 3)
            if getattr(st, "splash_both", False) is True:
                info["both"] = True
            if getattr(st, "death_air", False) is True and info["death_radius"] > 0:
                info["death_air"] = True
            if _num(st, "hall_rage_speed") > 0:
                info["hall_rage"] = [round(_num(st, "hall_rage_speed"), 3), round(_num(st, "hall_rage_mult", 1.0), 3)]
            if _num(st, "death_rage_radius") > 0:
                info["death_rage"] = [_num(st, "death_rage_radius"), _num(st, "death_rage_time"),
                                      round(_num(st, "death_rage_boost"), 3)]
            if _num(st, "log_roll") > 0:
                info["log"] = [_num(st, "log_roll"), _num(st, "pushback")]
            if getattr(st, "hero", False):
                gear = getattr(self.w, "_gear", None)
                try:
                    pieces = tuple(int(g) for g in gear(name)) if callable(gear) else ()
                except Exception:
                    pieces = ()
                th = getattr(self.w, "attacker_th", None)
                info.update(_hero_gear(str(name), int(_num(st, "level", 1)), th if isinstance(th, int) else None, pieces))
            self.troop_info[name] = info
        return self.troop_types.index(name)

    def _source(self, w, u, units, dead, heroes=()) -> tuple[str, int]:
        """What brought unit `u` onto the field, as (name, unit id): the witch
        whose wave it is, the hero whose ability fired this tick, the unit
        that just fell and broke into it, or a skeleton spell (id -1).
        ("", -1) when none of these can be told."""
        name = u.stats.name
        owner = getattr(u, "owner", None)
        if owner is not None and getattr(u.stats, "pet", False) is True and hasattr(owner, "id"):
            return str(owner.stats.name), int(owner.id)        # a pet comes down with its hero
        for o in units:
            raised = getattr(o, "raised", None)
            if raised and any(s is u for s in raised):
                return str(o.stats.name), int(o.id)
        # A siege barracks lets its troops out where it stands (the nearest one
        # that lets out this kind; they may have taken a step since).
        best, best_d = None, 1.0
        for o in units:
            spawns = getattr(o.stats, "spawns", None)
            if spawns and o is not u and any(isinstance(item, (tuple, list)) and item and item[0] == name for item in spawns):
                d = (o.x - u.x) ** 2 + (o.y - u.y) ** 2
                if d <= best_d:
                    best, best_d = o, d
        if best is not None:
            return str(best.stats.name), int(best.id)
        mine = [h for h in heroes if _hero_summons(str(h.stats.name)) in ("", name)]
        if mine and getattr(u, "summoned", False):
            hero = min(mine, key=lambda h: (h.x - u.x) ** 2 + (h.y - u.y) ** 2)
            return str(hero.stats.name), int(hero.id)
        best, best_d = None, float("inf")
        for o in units:
            if not _alive(o) and o.id not in dead and getattr(o.stats, "splits_into", "") == name:
                d = (o.x - u.x) ** 2 + (o.y - u.y) ** 2
                if d < best_d:
                    best, best_d = o, d
        if best is not None:
            return str(best.stats.name), int(best.id)
        # A yetimite: out of the yeti it was in (he lets them out where he stands, or falls).
        for o in units:
            if _num(o.stats, "mites") > 0 and getattr(o.stats, "summons", "") == name:
                d = (o.x - u.x) ** 2 + (o.y - u.y) ** 2
                if d < best_d:
                    best, best_d = o, d
        if best is not None and best_d <= 1.0:
            return str(best.stats.name), int(best.id)
        for sp in reversed(getattr(w, "spells_cast", None) or ()):
            info = _spell_info(str(getattr(sp, "name", "")), int(_num(sp, "level", 1))) or {}
            r = _num(sp, "radius") + 1.0
            if info.get("effect") == "skeletons" and (_num(sp, "x") - u.x) ** 2 + (_num(sp, "y") - u.y) ** 2 <= r * r:
                return str(sp.name), -1
        try:
            from . import stats

            return str(stats.summoner(name) or ""), -1
        except Exception:
            return "", -1

    @staticmethod
    def _clone_source(w, u) -> tuple[str, int]:
        """The clone spell that copied unit `u`: the latest one cast over it."""
        for sp in reversed(getattr(w, "spells_cast", None) or ()):
            info = _spell_info(str(getattr(sp, "name", "")), int(_num(sp, "level", 1))) or {}
            r = _num(sp, "radius") + 1.0
            if info.get("effect") == "clone" and (_num(sp, "x") - u.x) ** 2 + (_num(sp, "y") - u.y) ** 2 <= r * r:
                return str(sp.name), -1
        return "clone_spell", -1

    def _new_troops(self, w) -> None:
        """Troops that appeared since the last frame: dropped by the attacker
        (deploy events), or not from the army at all (summons: brought in by
        a hero's ability, raised by a witch, broken off a golem, let out of a
        siege barracks, the attacker's clan castle troops)."""
        frame = len(self.frames)
        new = w.troops[self._n_troops:]
        recalls = self._recalls(w)
        self._transforms(w)
        self._revives(w)
        self._arrivals(w)
        army = getattr(w, "army_total", None)
        army = army if isinstance(army, dict) else None
        left = getattr(w, "army_left", None)
        left = left if isinstance(left, dict) and army is not None else None
        # How many of each the attacker dropped since the last frame: what the
        # army has given out (World.army_left), plus what a recall gave back.
        given = None
        if left is not None and self._left is not None:
            given = {}
            for name, n in self._left.items():
                given[name] = n - left.get(name, 0)
            for name, n in left.items():
                if name not in self._left:
                    given[name] = -n
            for tid in recalls:
                if 0 <= tid < len(w.troops):
                    name = w.troops[tid].stats.name
                    given[name] = given.get(name, 0) + 1
        self._left = dict(left) if left is not None else None
        self._meteor_rows = ([], [])
        if not new:
            return
        castle = {}
        for st in getattr(w, "castle_troops", None) or ():
            name = getattr(st, "name", None)
            if isinstance(name, str):
                castle[name] = castle.get(name, 0) + 1
        carrier = self._carrier(w)
        # Abilities of this frame and the one before (a hero's ability as he
        # falls brings its units in on the next tick).
        names = [str(item[0]) for item in (getattr(w, "abilities_used", None) or ())[self._ab_before:]]
        heroes = [t for t in w.troops if t.stats.name in names and not getattr(t, "summoned", False)]
        for t in new:
            self._type_index(t)
            name = t.stats.name
            when = round(_num(t, "deployed_at", w.time), 1)
            if name in self._raised and getattr(t.stats, "hero", False) and not getattr(t, "summoned", False):
                # A hero a revive spell brought back: the army's hero again, not a summons.
                self._raised.remove(name)
                was = max((o.id for o in w.troops[:self._n_troops]
                           if o.stats.name == name and not _alive(o) and not getattr(o, "summoned", False)), default=-1)
                self.revives.append({"frame": frame, "t": when, "hero": name, "id": int(t.id), "was": int(was),
                                     "how": "spell", "x": _r2(t.x), "y": _r2(t.y)})
                continue
            summoned = bool(getattr(t, "summoned", False))
            clone = _num(t, "clone_until") > 0
            dropped = not summoned and not clone and (army is None or name in army)
            if dropped and given is not None:
                if given.get(name, 0) > 0:
                    given[name] -= 1
                else:
                    dropped = False
            if not dropped and not summoned and not clone and self._castle_seen.get(name, 0) < castle.get(name, 0):
                # The attacker's clan castle troops: not given out by the army
                # (they come out of a siege machine, or all at once).
                self._castle_seen[name] = self._castle_seen.get(name, 0) + 1
                self._spawned.add(t.id)
                by, src = carrier
                self._add_summon(frame, when, t, by, src, castle=True)
                continue
            if not dropped:
                self._spawned.add(t.id)        # it came out of another unit, or a clone spell copied it
                if t.id in self._turned and 0 <= self._turned[t.id] < len(w.troops):
                    druid = w.troops[self._turned[t.id]]
                    by, src = str(druid.stats.name), int(druid.id)      # a druid that turned into a bear
                elif t.id in self._knight_of and 0 <= self._knight_of[t.id] < len(w.troops):
                    witch = w.troops[self._knight_of[t.id]]
                    by, src = str(witch.stats.name), int(witch.id)      # a ruin witch's knight
                elif (meteor := self._meteor(w, t)) is not None:
                    by, src = meteor                                         # a meteor golem came apart, or joined again
                elif self._barrel_of(w, t) is not None:
                    launcher = self._barrel_of(w, t)
                    by, src = str(launcher.stats.name), int(launcher.id)    # out of a troop launcher's (or sky wagon's) barrel
                else:
                    by, src = self._clone_source(w, t) if clone else self._source(w, t, w.troops, self._dead, heroes)
                self._add_summon(frame, when, t, by, src)
                continue
            entry = {"frame": frame, "t": when, "troop": name, "x": _r2(t.x), "y": _r2(t.y), "id": int(t.id)}
            if carrier[1] == t.id:
                entry["carries"] = True
            back = self._waiting.get(name)
            if back:
                entry.update(back=True, hp=back.pop(0))
            self.deploys.append(entry)
        self._n_troops = len(w.troops)

    def _add_summon(self, frame: int, when: float, t, by: str, src: int, castle: bool = False) -> None:
        """List a unit that was not dropped from the army (with the ones just
        before it, when they came out of the same thing on the same frame)."""
        last = self.summons[-1] if self.summons else None
        if (last and last["frame"] == frame and last["troop"] == t.stats.name and last["id"] + last["n"] == t.id
                and last.get("by", "") == by and last.get("from", -1) == src and last.get("castle", False) == castle):
            last["n"] += 1
            return
        entry = {"frame": frame, "t": when, "troop": t.stats.name, "x": _r2(t.x), "y": _r2(t.y), "id": int(t.id), "n": 1}
        if by:
            entry.update(by=by, **{"from": src})
        if castle:
            entry["castle"] = True
        self.summons.append(entry)

    @staticmethod
    def _carrier(w) -> tuple[str, int]:
        """The siege machine that carries (or carried) the attacker's clan
        castle troops (World.castle_carrier), or the clan castle itself (-1)
        when they are dropped without one."""
        cid = getattr(w, "castle_carrier", None)
        if isinstance(cid, int) and not isinstance(cid, bool) and 0 <= cid < len(w.troops):
            return str(w.troops[cid].stats.name), cid
        return "clan_castle", -1

    def _transforms(self, w) -> None:
        """Druids that turned into bears since the last frame (World.transforms)."""
        turned = getattr(w, "transforms", None)
        if not isinstance(turned, list):
            return
        for item in turned[self._n_transforms:]:
            try:
                druid, bear = int(item[1]), int(item[2])
            except (TypeError, ValueError, IndexError):
                continue
            self._turned[bear] = druid
            self._turned_from.add(druid)
        self._n_transforms = len(turned)

    def _arrivals(self, w) -> None:
        """Town hall 16 units that came out since the last frame: a ruin
        witch's knights (World.knights) and troop launcher barrels (World.barrels)."""
        raised = getattr(w, "knights", None)
        if isinstance(raised, list):
            for item in raised[self._n_knights:]:
                try:
                    self._knight_of[int(item[2])] = int(item[1])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_knights = len(raised)
        thrown = getattr(w, "barrels", None)
        self._barrels = []
        if isinstance(thrown, list):
            for item in thrown[self._n_barrels:]:
                try:
                    row = [int(item[1]), _r2(item[2]), _r2(item[3])]
                    if len(item) > 4 and isinstance(item[4], str) and item[4]:
                        row.append(item[4])      # which siege machine threw it
                    self._barrels.append(row)
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_barrels = len(thrown)

    def _meteor(self, w, t) -> tuple[str, int] | None:
        """Town hall 17: where a new meteormite or meteor golem came from, as
        (name, unit id): the golem that came apart (a meteormite with its
        golem set; the one that stayed stands where the golem stood) or the
        meteormite where two joined (a golem that is a summons). None for
        anything else. Notes the split or join for the frame and the deaths."""
        golem = getattr(t, "golem", None)
        old = w.troops[:self._n_troops]
        if golem is not None and getattr(t, "partner", None) is not None:
            stay = t if getattr(t, "rejoin", False) else t.partner
            thrown = stay.partner if stay is not t else t
            for g in old:
                if (not _alive(g) and g.id not in self._dead and g.stats.name == getattr(golem, "name", None)
                        and (g.x - stay.x) ** 2 + (g.y - stay.y) ** 2 < 1e-6):
                    if g.id not in self._split:
                        self._split.add(g.id)
                        self._meteor_rows[0].append([int(g.id), int(thrown.id), int(stay.id)])
                    return str(g.stats.name), int(g.id)
            return None
        hurls = getattr(t.stats, "hurls", "")
        if not (isinstance(hurls, str) and hurls and getattr(t, "summoned", False)):
            return None
        for b in old:
            a = getattr(b, "partner", None)
            if (b.stats.name == hurls and not _alive(b) and b.id not in self._dead and a is not None
                    and not _alive(a) and (b.x - t.x) ** 2 + (b.y - t.y) ** 2 < 1e-6):
                if b.id not in self._joined:
                    self._joined.update((int(a.id), int(b.id)))
                    self._meteor_rows[1].append([int(t.id), int(a.id), int(b.id)])
                return str(b.stats.name), int(b.id)
        return None

    def _barrel_of(self, w, t):
        """The troop launcher whose barrel unit `t` came out of (a barrel that
        landed since the last frame, right where it stands), or None."""
        best, best_d = None, 1.0
        for lid, x, y, *_ in self._barrels:
            d = (t.x - x) ** 2 + (t.y - y) ** 2
            if d <= best_d and 0 <= lid < len(w.troops):
                best, best_d = w.troops[lid], d
        return best

    def _revives(self, w) -> None:
        """Heroes brought back since the last frame (World.revives): by a
        revive spell (a new unit, matched as it shows up) or by a phoenix (the
        same unit)."""
        done = getattr(w, "revives", None)
        if not isinstance(done, list):
            return
        for item in done[self._n_revives:]:
            try:
                name, how = str(item[1]), str(item[2])
            except (TypeError, IndexError):
                continue
            if how == "spell":
                self._raised.append(name)
                continue
            hero = next((t for t in reversed(w.troops) if t.stats.name == name and not getattr(t, "summoned", False)), None)
            self.revives.append({"frame": len(self.frames), "t": round(_num(w, "time"), 1), "hero": name,
                                 "id": int(hero.id) if hero is not None else -1,
                                 "was": int(hero.id) if hero is not None else -1, "how": how,
                                 "x": _r2(hero.x) if hero is not None else 0.0, "y": _r2(hero.y) if hero is not None else 0.0})
        self._n_revives = len(done)

    def _recalls(self, w) -> list[int]:
        """Units a recall spell took back since the last frame (World.recalls)."""
        out = []
        recalls = getattr(w, "recalls", None)
        if isinstance(recalls, list):
            for item in recalls[self._n_recalls:]:
                try:
                    ids = [int(i) for i in item[1]]
                except (TypeError, ValueError, IndexError):
                    continue
                out += ids
                self._recall_queue.append(ids)
            self._n_recalls = len(recalls)
        for tid in out:
            self._recalled.add(tid)
            if 0 <= tid < len(w.troops):
                t = w.troops[tid]
                # The hit points it keeps (the sim zeroes them as it takes it off the field).
                hp = self._hp_kept.get(tid, 1.0)
                self._waiting.setdefault(str(t.stats.name), []).append(hp)
        return out

    def _new_abilities(self, w) -> None:
        used = getattr(w, "abilities_used", None) or ()
        self._ab_before = self._n_abilities
        for item in used[self._n_abilities:]:
            name, when = str(item[0]), float(item[1]) if len(item) > 1 else float(w.time)
            hero = next((t for t in reversed(w.troops)
                         if t.stats.name == name and not getattr(t, "summoned", False)), None)
            entry = {"frame": len(self.frames), "t": round(when, 1), "hero": name,
                     "id": int(hero.id) if hero is not None else -1,
                     "x": _r2(hero.x) if hero is not None else 0.0, "y": _r2(hero.y) if hero is not None else 0.0,
                     "auto": hero is not None and not _alive(hero)}
            self.abilities.append(entry)
        self._n_abilities = len(used)

    def _new_spells(self, w) -> None:
        """Spells cast since the last frame. They never show up in w.troops."""
        cast = getattr(w, "spells_cast", None) or ()
        for sp in cast[self._n_spells:]:
            name = str(getattr(sp, "name", "spell"))
            level = int(_num(sp, "level", 1))
            x, y, radius = _num(sp, "x"), _num(sp, "y"), _num(sp, "radius")
            when = round(_num(sp, "time", w.time), 1)
            info = _spell_info(name, level) or {}
            stun = info.get("stun", 0.0)
            totem = info.get("effect") == "totem"
            if totem:
                stun = info.get("landing_stun", 0.0)     # a totem stuns the defenses it lands among
            # The sim stuns the defenses a strike leaves standing, usually for
            # less than the tick between two frames, so it is worked out here.
            stunned = []
            if stun > 0:
                for b in w.buildings:
                    st = b.stats
                    if totem:
                        if not ((getattr(st, "is_defense", False) or getattr(b, "awake", False)) and _alive(b)):
                            continue
                    elif not (getattr(st, "is_defense", False) and _alive(b)) or getattr(st, "lightning_immune", False):
                        continue
                    if getattr(b, "hidden", False):
                        continue
                    size = int(getattr(st, "size", 1))
                    dx = max(b.x - x, 0.0, x - (b.x + size))
                    dy = max(b.y - y, 0.0, y - (b.y + size))
                    if dx * dx + dy * dy <= radius * radius:
                        stunned.append(int(b.id))
            frame = len(self.frames)
            entry = {
                "frame": frame, "t": when, "name": name, "level": level,
                "x": _r2(x), "y": _r2(y), "radius": radius, "stun": stun, "stunned": stunned,
            }
            if info.get("effect"):
                entry["effect"] = info["effect"]
            duration = _num(sp, "duration", info.get("duration", 0.0))
            if duration > 0:
                entry["duration"] = round(duration, 2)
            if info.get("effect") == "overgrowth":
                self._grow_cast = True
            if info.get("effect") == "recall" and self._recall_queue:
                entry["recalled"] = self._recall_queue.pop(0)
            if totem:
                summons = info.get("summons", "totem")
                standing = [t for t in w.troops if t.stats.name == summons and _alive(t)
                            and (t.x - x) ** 2 + (t.y - y) ** 2 < 1e-6]
                if standing:
                    entry["totem"] = int(standing[-1].id)
            if info.get("effect") == "jump":
                walls = [int(b.id) for b in w.buildings if _num(b, "jumped") > 0 and _alive(b)
                         and getattr(b.stats, "category", "") == "wall" and _footprint_d2(b, x, y) <= radius * radius]
                if walls:
                    entry["walls"] = walls
            self.spells.append(entry)
            self.deploys.append({
                "frame": frame, "t": when, "troop": name, "x": _r2(x), "y": _r2(y),
                "spell": True, "level": level, "radius": radius,
            })
        self._n_spells = len(cast)

    def _trap_changes(self, w) -> list:
        changed = []
        for i, trap in enumerate(_traps(w)):
            state = _trap_state(trap)
            rest = _trap_rest(trap)
            px = _r2(_num(trap, "px", rest[0]))
            py = _r2(_num(trap, "py", rest[1]))
            # A trap nothing has been recorded for yet is armed, where it rests.
            key = (state, px, py)
            if key == self._trap.get(i, (TRAP_ARMED, *rest)):
                continue
            self._trap[i] = key
            at = getattr(trap, "triggered_at", None)
            target = getattr(trap, "target", None)
            changed.append([i, state, px, py, -1 if at is None else round(float(at), 1),
                            int(getattr(target, "id", -1)) if target is not None else -1])
        return changed

    def _projectiles(self, w) -> list:
        shots = getattr(w, "projectiles", None)
        if shots is None:
            return []
        self.has_projectiles = True
        rows, seen = [], {}
        for p in shots:
            known = self._shots.get(id(p))
            if known is None:
                known = (self._next_shot, p)
                self._next_shot += 1
            seen[id(p)] = known
            rows.append([known[0], _r2(_num(p, "x")), _r2(_num(p, "y")),
                         _r2(_num(p, "target_x", _num(p, "x"))), _r2(_num(p, "target_y", _num(p, "y"))),
                         str(getattr(p, "kind", "")), _num(p, "splash"), *_projectile_start(p)])
        self._shots = seen
        return rows

    def _defenders(self, w) -> tuple[list, list, list]:
        """(rows of the base's units on the field, the ones that died this
        tick, their hits on troops this tick)."""
        units = getattr(w, "defenders", None) or ()
        frame = len(self.frames)
        for d in units[self._n_defenders:]:
            self._type_index(d)
            entry = {"frame": frame, "t": round(_num(d, "deployed_at", w.time), 1), "troop": d.stats.name,
                     "level": int(_num(d.stats, "level", 1)), "id": int(d.id), "x": _r2(d.x), "y": _r2(d.y),
                     "home": _building_id(getattr(d, "home", None))}
            if getattr(d.stats, "hero", False):
                entry["hero"] = True
            if getattr(d.stats, "summoned_only", False) and frame > 0:
                by, src = self._source(w, d, units, self._dead_defenders)
                if src >= 0:
                    entry.update(by=by, **{"from": src})
            self.defenders.append(entry)
        self._n_defenders = len(units)
        rows, died, hits = [], [], []
        tick = _last_tick(w)
        flyers = None
        for d in units:
            if _alive(d):
                foe = getattr(d, "foe", None)
                flags = _unit_flags(d, tick)
                if flags & FLAG_POISONED and self._venom.get(d.id, -1) >= tick:
                    flags |= FLAG_VENOM
                if _num(d.stats, "tantrum_radius") > 0:
                    if flyers is None:
                        flyers = [o for o in units if _alive(o) and _troop_flies(o)]
                    if _alone(d, flyers):
                        flags |= FLAG_TANTRUM
                rows.append([int(d.id), self._type_index(d), _r2(d.x), _r2(d.y), _hp_fraction(d),
                             _unit_id(foe), flags])
                if foe is not None and getattr(d, "foe_close", True) and _hit_now(d, w):
                    hits.append([HIT_TROOP, int(d.id), _unit_id(foe), _r2(d.x), _r2(d.y), _r2(foe.x), _r2(foe.y)])
            elif d.id not in self._dead_defenders:
                self._dead_defenders.add(d.id)
                died.append([int(d.id), _r2(d.x), _r2(d.y)])
        return rows, died, hits

    def _fired(self, b, w) -> bool:
        """Did defense b fire on this tick? Its cooldown only counts down
        between shots and goes back up on the tick it fires (to attack_speed,
        or a little less when the period is not a whole number of ticks and
        the sim carries the fraction over: an X-Bow, an inferno tower, a
        slowed defense), so a rise since the last frame marks a shot. With
        no last frame to go by, the cooldown is exactly attack_speed then."""
        cd = getattr(b, "cooldown", None)
        try:
            cd = float(cd)
        except (TypeError, ValueError):
            return False
        before = self._cooldown.get(b.id)
        self._cooldown[b.id] = cd
        if w.time <= 0:
            return False
        if before is None:
            return cd == _num(b.stats, "attack_speed") and cd > 0
        return cd > before + 1e-9

    def _burst_fired(self, b, w) -> bool:
        """Did a defense that fires in bursts (a firespitter, a multi-gear
        tower in fast_attack mode) fire on this tick? Several shots can fall
        in one tick, so its cooldown does not tell; the shots left in its
        burst (`shells`) change on every tick it fires."""
        shells = getattr(b, "shells", None)
        if not isinstance(shells, int) or isinstance(shells, bool):
            return _num(b.stats, "attack_speed") > 0 and self._fired(b, w)
        before = self._shells.get(b.id)
        self._shells[b.id] = shells
        return w.time > 0 and before is not None and shells != before

    def __call__(self, w) -> None:
        self._new_troops(w)
        self._new_spells(w)
        self._new_abilities(w)

        # Buildings: only record HP that changed (the viewer accumulates).
        changed = []
        stunned = []
        chilled = []
        for b in w.buildings:
            hp = _hp_fraction(b)
            if hp != self._hp.get(b.id):
                self._hp[b.id] = hp
                changed.append([b.id, hp])
            stun = _num(b, "stun")
            if stun > 0 and hp > 0:
                stunned.append([b.id, round(stun, 2)])
            if hp > 0 and _num(b, "chill") > 0:
                chilled.append(int(b.id))
        revealed = [i for i, b in self._still_hidden.items() if not getattr(b, "hidden", False)]
        for i in revealed:
            del self._still_hidden[i]
        tangled = self._tangles(w)
        chains_healed = self._heal_chains(w)

        troops = []
        deaths = []
        foes = []
        healing = []
        tick = _last_tick(w)
        flyers = None
        for t in w.troops:
            if _alive(t):
                flags = _unit_flags(t, tick)
                if t.id in self._spawned:
                    flags |= FLAG_SUMMONED
                if _num(t.stats, "tantrum_radius") > 0:
                    if flyers is None:
                        flyers = [o for o in w.troops if _alive(o) and _troop_flies(o)]
                    if _alone(t, flyers):
                        flags |= FLAG_TANTRUM
                hp = self._hp_kept[t.id] = _hp_fraction(t)
                troops.append([
                    t.id, self._type_index(t),
                    _r2(t.x), _r2(t.y), hp,
                    _building_id(getattr(t, "target", None)),
                    _building_id(getattr(t, "blocking_wall", None)),
                    flags,
                ])
                foe = getattr(t, "foe", None)
                if foe is not None and _alive(foe):
                    foes.append([t.id, _unit_id(foe)])
                if _num(t.stats, "heal") > 0:
                    patient = getattr(t, "patient", None)
                    if patient is not None and _alive(patient):
                        state = HEAL_MOVING
                        if _heals_in_range(t.stats):
                            # A druid or a unicorn: healing while the patient is within its range.
                            reach = _num(t.stats, "range")
                            if (patient.x - t.x) ** 2 + (patient.y - t.y) ** 2 <= reach * reach + 1e-9:
                                state = HEAL_PULSE if _hit_now(t, w) else HEAL_ON
                        elif getattr(t, "foe_close", False):
                            state = HEAL_PULSE if _hit_now(t, w) else HEAL_ON
                        healing.append([t.id, _unit_id(patient), state])
            elif t.id not in self._dead:
                self._dead.add(t.id)
                self._type_index(t)
                flags = DEATH_EJECTED if getattr(t, "ejected", False) else 0
                if 0 < _num(t, "clone_until") <= tick:
                    # A clone whose time ran out: the sim takes it away at the end of
                    # the tick its time is up, with nothing to show for it.
                    flags |= DEATH_VANISHED
                if t.id in self._recalled:
                    flags |= DEATH_RECALLED
                if t.id in self._turned_from:
                    flags |= DEATH_TURNED
                if _burnt_out(t, tick):
                    flags |= DEATH_SPENT
                if t.id in self._split:
                    flags |= DEATH_SPLIT
                if t.id in self._joined:
                    flags |= DEATH_JOINED
                deaths.append([t.id, _r2(t.x), _r2(t.y), flags])
        self._siege_breaks(w, deaths)
        shields, logs = self._throws(w)

        shots = []
        # Attacks that happened this tick (for projectile/explosion animation).
        # The sim resets cooldown to exactly attack_speed on the tick something
        # attacks, so that equality marks a shot.
        # Dead units stop updating, so their cooldown freezes: only live ones
        # count, plus a suicide troop exactly once, on the tick it explodes.
        fired = []
        beams = []
        woke = []
        for b in self._eagles:
            if b.id not in self._awake and _alive(b) and _eagle_awake(b, w):
                self._awake.add(b.id)
                woke.append(int(b.id))
        for b in self._teslas:
            if b.id not in self._awake and _alive(b) and getattr(b, "awake", False):
                self._awake.add(b.id)
                woke.append(int(b.id))
        volleys = []
        for b in w.buildings:
            st = b.stats
            tgt = getattr(b, "target", None)
            if not (_alive(b) and _shoots(b)):
                continue
            if _num(st, "burst_shots") > 0:
                shot = self._burst_fired(b, w)       # town hall 17: bursts (several shots in a tick)
            else:
                shot = _num(st, "attack_speed") > 0 and self._fired(b, w)
            if tgt is None and b.id in self._awake:
                # An eagle artillery aims at a spot, by the unit it picked: while a burst is on.
                aim = getattr(b, "aim", None)
                if isinstance(aim, tuple) and len(aim) > 2 and (shot or _num(b, "shells") > 0):
                    tgt = aim[2]
                    if shot and hasattr(tgt, "id"):
                        fired.append([b.id, int(tgt.id), _r2(aim[0]), _r2(aim[1])])
                        shot = False      # its shell goes to the spot, not after the unit
            if tgt is None or _is_building(tgt) or not hasattr(tgt, "x"):
                continue
            if _alive(tgt):
                shots.append([b.id, tgt.id])
            if _num(st, "push") > 0:
                continue          # an air sweeper blows: its gusts are in "gu"
            if getattr(b, "beam", False) or getattr(st, "ramp", False) or getattr(st, "multi", False):
                # An inferno tower: a beam, not shots. Single mode: its target; multi: every one.
                on = [u for u in (getattr(b, "beams", None) or (tgt,)) if _alive(u) and hasattr(u, "id")]
                if on:
                    beams.append([int(b.id), _inferno_heat(b, w), *(int(u.id) for u in on)])
            # The shot that kills its target still counts as fired.
            if shot:
                fired.append([b.id, tgt.id, _r2(tgt.x), _r2(tgt.y)])
                if _num(st, "archers") > 0:
                    # A multi-archer tower's volley: a row for each other unit an arrow went to.
                    for u in getattr(b, "beams", None) or ():
                        if u is not tgt and hasattr(u, "id") and hasattr(u, "x"):
                            fired.append([b.id, int(u.id), _r2(u.x), _r2(u.y)])
                if getattr(st, "artillery", False) is True:
                    # An inferno artillery's volley: the unit each new fireball flies at.
                    aimed = [p.target for p in getattr(w, "projectiles", None) or ()
                             if getattr(p, "source", None) is b and id(p) not in self._shots
                             and hasattr(getattr(p, "target", None), "id")]
                    if tgt not in aimed:
                        aimed.insert(0, tgt)       # its first fireball (at the nearest unit) landed at once
                    if aimed:
                        volleys.append([int(b.id), *(int(u.id) for u in aimed)])
                        for u in dict.fromkeys(aimed):
                            if u is not tgt and hasattr(u, "x"):
                                fired.append([b.id, int(u.id), _r2(u.x), _r2(u.y)])
        hits = []
        unit_hits = []
        drops = []
        for t in w.troops:
            if not _hit_now(t, w):
                continue
            boom = bool(getattr(t.stats, "suicide", False)) and not _alive(t)
            if boom:
                if t.id in self._exploded:
                    continue
                self._exploded.add(t.id)
                for d in deaths:
                    if d[0] == t.id:
                        d[3] |= DEATH_EXPLODED
            elif not _alive(t):
                continue
            foe = getattr(t, "foe", None)
            st = t.stats
            if foe is not None and hasattr(foe, "x"):
                # It is fighting a defending unit, not a building.
                if getattr(t, "foe_close", True):
                    unit_hits.append([HIT_DEFENDER, t.id, _unit_id(foe), _r2(t.x), _r2(t.y), _r2(foe.x), _r2(foe.y)])
                    if _num(st, "poison_dps") > 0 and _num(st, "poison_time") > 0:
                        # A headhunter's poison: it lasts a moment after her last hit.
                        self._venom[_unit_id(foe)] = tick + int(round(_num(st, "poison_time") / _tick_seconds()))
                continue
            victim = getattr(t, "blocking_wall", None) or getattr(t, "target", None)
            if victim is None and getattr(st, "siege", False) is True:
                victim = getattr(t, "engaged", None)       # a wall wrecker rams what is in its way
            if _is_building(victim):
                hits.append([t.id, victim.id, _r2(t.x), _r2(t.y), int(boom)])
                if _num(st, "slow") > 0 and getattr(victim.stats, "is_defense", False):
                    self._iced[victim.id] = tick + 1 + int(round(_num(st, "slow_time") / _tick_seconds()))
            elif getattr(st, "siege", False) is True and _troop_flies(t) and _alive(t):
                drops.append([int(t.id), _r2(t.x), _r2(t.y)])    # a battle blimp's bomb on what is under it
        iced = [i for i in chilled if self._iced.get(i, -1) > tick]
        chains, bolts = self._bolts(w)
        weight = _deployed_weight(w) if self._eagles else None
        weighed = None                 # (0 is left out: nothing is down before anything is dropped)
        if weight is not None and weight != self._weight:
            self._weight = weighed = weight

        defenders, defenders_died, defender_hits = self._defenders(w)
        builders, repairs, flings, clouds, pulses = self._th14(w)
        casts, cloaks, stuns, breaths, fires = self._th15(w, flings)
        ricochets, aims, rubble, cleared, foxes = self._th16(w)
        pools, knocks, hurls, walkers = self._th17(w)
        stages, zaps, logs18 = self._th18(w)
        spikes = self._th19(w, woke)
        gusts = getattr(w, "gusts", None) or ()
        blown = [[int(g[1]), round(float(g[2]), 3)] for g in gusts[self._n_gusts:]]
        self._n_gusts = len(gusts)

        frame = {
            "t": round(w.time, 1), "b": changed, "tr": troops, "sh": shots,
            "fd": fired, "ft": hits, "d": round(float(w.destruction), 4), "s": int(w.stars),
        }
        # Optional records: only present in the frames that have any.
        for key, rows in (("tp", self._trap_changes(w)), ("dd", deaths), ("bs", stunned),
                          ("pj", self._projectiles(w)), ("df", defenders), ("dk", defenders_died),
                          ("tf", foes), ("uh", unit_hits + defender_hits), ("hl", healing),
                          ("gu", blown), ("rv", revealed), ("bc", chilled), ("ob", _orbs(w)), ("ib", beams),
                          ("aw", woke), ("ch", chains), ("eb", bolts), ("wt", weighed), ("bi", iced),
                          ("og", tangled), ("sb", drops), ("rs", shields), ("lg", logs),
                          ("bu", builders), ("rp", repairs), ("ff", flings), ("pc", clouds), ("ea", pulses),
                          ("hc", chains_healed), ("tc", casts), ("cl", cloaks), ("su", stuns), ("fb", breaths),
                          ("fi", fires), ("rc", ricochets), ("ma", aims), ("ru", rubble), ("rx", cleared),
                          ("br", self._barrels), ("fx", foxes), ("av", volleys), ("fp", pools), ("kb", knocks),
                          ("mh", hurls), ("ms", self._meteor_rows[0]), ("mj", self._meteor_rows[1]),
                          ("mw", walkers), ("rg", stages), ("zp", zaps), ("gl", logs18), ("sk", spikes)):
            if rows:
                frame[key] = rows
        self.frames.append(frame)
        self._pos = {row[0]: (row[2], row[3]) for row in troops}

    def _th14(self, w) -> tuple[list, list, list, list, list]:
        """What town hall 14 adds to a frame: the builders (when any of them
        changed), repairs, flame flinger shots that landed, new poison clouds
        and electro titan aura hits, from the sim's own lists."""
        builders, repairs, flings, clouds, pulses = [], [], [], [], []
        walking = getattr(w, "builders", None)
        if isinstance(walking, list) and (walking or self._builders):
            rows = []
            for b in walking:
                hut, target = getattr(b, "hut", None), getattr(b, "target", None)
                if hut is None:
                    continue
                rows.append([int(hut.id), _r2(_num(b, "x")), _r2(_num(b, "y")), _building_id(target),
                             int(bool(getattr(b, "busy", False)))])
            if rows != self._builders:
                self._builders = builders = rows
        done = getattr(w, "repairs", None)
        if isinstance(done, list):
            for item in done[self._n_repairs:]:
                try:
                    repairs.append([int(item[1]), int(item[2]), round(float(item[3]), 1)])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_repairs = len(done)
        landed = getattr(w, "flings", None)
        if isinstance(landed, list):
            for item in landed[self._n_flings:]:
                try:
                    flings.append([int(item[1]), _r2(item[2]), _r2(item[3])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_flings = len(landed)
        tick = _last_tick(w)
        live = getattr(w, "_clouds", None)
        if isinstance(live, list) and (live or self._clouds):
            seen = {}
            for cl in live:
                seen[id(cl)] = cl
                if id(cl) in self._clouds:
                    continue
                try:
                    clouds.append([_r2(cl[1]), _r2(cl[2]), _r2(math.sqrt(float(cl[3]))),
                                   round(max(0, int(cl[0]) - tick) * _tick_seconds(), 1)])
                except (TypeError, ValueError, IndexError):
                    continue
            self._clouds = seen
        for t in getattr(w, "_titans", None) or ():
            due = getattr(t, "aura_tick", None)
            if not isinstance(due, int) or isinstance(due, bool) or not _alive(t):
                continue
            every = max(1, int(round(_num(t.stats, "aura_speed") / _tick_seconds())))
            if self._titans.get(t.id) != due and due == tick + every and _num(t, "frozen") <= tick:
                pulses.append(int(t.id))
            self._titans[t.id] = due
        return builders, repairs, flings, clouds, pulses

    def _th15(self, w, flings: list) -> tuple[list, list, list, list, list]:
        """What town hall 15 adds to a frame, from the sim's own lists: spell
        tower casts, buildings an invisibility tower hid, battle drill and
        diggy stuns, flame blowers, and the fires firemites left (the fires
        that are not a flame flinger's shot landing this tick)."""
        casts, cloaks, stuns, breaths, fires = [], [], [], [], []
        tick = _last_tick(w)
        done = getattr(w, "tower_casts", None)
        if isinstance(done, list):
            for item in done[self._n_casts:]:
                try:
                    casts.append([int(item[1]), _r2(item[3]), _r2(item[4])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_casts = len(done)
        count = _num(w, "cloakings", 0.0)
        if count != self._cloakings:
            self._cloakings = count
            for b in w.buildings:
                until = int(_num(b, "cloaked_until"))
                if until > tick and getattr(b, "hidden", False) and self._cloaked.get(b.id) != until:
                    self._cloaked[b.id] = until
                    cloaks.append([int(b.id), until - tick])
        done = getattr(w, "stuns", None)
        if isinstance(done, list):
            for item in done[self._n_stuns:]:
                try:
                    stuns.append([int(item[1]), *(int(i) for i in item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_stuns = len(done)
        done = getattr(w, "breaths", None)
        if isinstance(done, list):
            for item in done[self._n_breaths:]:
                try:
                    breaths.append([int(item[1]), round(float(item[2]), 3)])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_breaths = len(done)
        live = getattr(w, "_fires", None)
        if isinstance(live, list) and (live or self._fires):
            landed = {(row[1], row[2]) for row in flings}
            seen = {}
            for fire in live:
                seen[id(fire)] = fire
                if id(fire) in self._fires:
                    continue
                try:
                    row = [_r2(fire[1]), _r2(fire[2]), _r2(fire[3]), round(max(0, int(fire[0]) - tick) * _tick_seconds(), 1)]
                except (TypeError, ValueError, IndexError):
                    continue
                if (row[0], row[1]) not in landed:
                    fires.append(row)
            self._fires = seen
        return casts, cloaks, stuns, breaths, fires

    def _th16(self, w) -> tuple[list, list, list, list, list]:
        """What town hall 16 adds to a frame: ricochets, multi-archer tower
        targets (when they changed), ruin witches' rubble (when it changed)
        and the rubble they finished clearing, and spirit foxes hiding.
        (Barrels are read with the new units, in _arrivals.)"""
        ricochets, volleys, rubble, cleared, foxes = [], [], [], [], []
        done = getattr(w, "ricochets", None)
        if isinstance(done, list):
            for item in done[self._n_ricochets:]:
                try:
                    ricochets.append([int(item[1]), int(item[2]), int(item[3])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_ricochets = len(done)
        for b in w.buildings:
            if _num(b.stats, "archers") <= 0:
                continue
            ids = tuple(int(u.id) for u in (getattr(b, "beams", None) or ()) if _alive(u) and hasattr(u, "id")) \
                if _alive(b) else ()
            if ids != self._volleys.get(b.id, ()):
                self._volleys[b.id] = ids
                volleys.append([int(b.id), *ids])
        for t in w.troops:
            if not getattr(t.stats, "rubble_summons", ""):
                continue
            before = self._witches.get(t.id)
            knights = int(_num(t, "knights"))
            if before is not None and knights > before[2] and before[0] >= 0:
                cleared.append([int(t.id), before[0]])      # done with it: its knight comes out a little later
            if not _alive(t):
                if before is not None and (before[0] >= 0 or knights > before[2]):
                    self._witches[t.id] = (-1, 0, knights)
                continue
            r = getattr(t, "rubble", None)
            now = (_building_id(r), int(_num(t, "vac_end") > 0 and r is not None), knights)
            if now != before:
                if now[:2] != (before or (-1, 0))[:2]:
                    rubble.append([int(t.id), now[0], now[1]])
                self._witches[t.id] = now
        hid = getattr(w, "fox_cloaks", None)
        if isinstance(hid, list):
            for item in hid[self._n_foxes:]:
                try:
                    foxes.append([int(item[1]), int(item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_foxes = len(hid)
        return ricochets, volleys, rubble, cleared, foxes

    def _th17(self, w) -> tuple[list, list, list, list]:
        """What town hall 17 adds to a frame, from the sim's lists: fire pools
        an inferno artillery's fireballs left (World._pools: [end tick, x, y,
        radius squared, ...]), giga bombs going off and the units they knocked
        back, meteor golem throws, and meteormites walking back to their
        other half. (Splits and joins are read with the new units.)"""
        pools, knocks, hurls, walkers = [], [], [], []
        tick = _last_tick(w)
        live = getattr(w, "_pools", None)
        if isinstance(live, list) and (live or self._pools):
            seen = {}
            for pool in live:
                seen[id(pool)] = pool
                if id(pool) in self._pools:
                    continue
                try:
                    pools.append([_r2(pool[1]), _r2(pool[2]), _r2(math.sqrt(float(pool[3]))),
                                  round(max(0, int(pool[0]) - tick) * _tick_seconds(), 1)])
                except (TypeError, ValueError, IndexError):
                    continue
            self._pools = seen
        done = getattr(w, "knockbacks", None)
        if isinstance(done, list):
            for item in done[self._n_knockbacks:]:
                try:
                    knocks.append([int(item[1]), *(int(i) for i in item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_knockbacks = len(done)
        done = getattr(w, "hurls", None)
        if isinstance(done, list):
            for item in done[self._n_hurls:]:
                try:
                    hurls.append([int(item[1]), _r2(item[2]), _r2(item[3])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_hurls = len(done)
            if done:
                for t in w.troops:
                    p = getattr(t, "partner", None)
                    if getattr(t, "rejoin", False) is True and _alive(t) and p is not None and _alive(p):
                        walkers.append([int(t.id), int(p.id)])
        return pools, knocks, hurls, walkers

    def _th18(self, w) -> tuple[list, list, list]:
        """What town hall 18 adds to a frame: revenge towers that moved to a
        new stage, super wizard tower bolts (World.zaps) and logger logs
        (World.guardian_logs: where each landed is its target's place in
        the last frame, the way it rolls is from the logger to there)."""
        stages, zaps, logs = [], [], []
        for b in w.buildings:
            if b.id in self._stages:
                k = int(_num(b, "stage"))
                if k != self._stages[b.id]:
                    self._stages[b.id] = k
                    stages.append([int(b.id), k])
        done = getattr(w, "zaps", None)
        if isinstance(done, list):
            for item in done[self._n_zaps:]:
                try:
                    zaps.append([int(item[1]), *(int(i) for i in item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_zaps = len(done)
        done = getattr(w, "guardian_logs", None)
        if isinstance(done, list):
            units = getattr(w, "defenders", None) or ()
            for item in done[self._n_glogs:]:
                try:
                    gid, ids = int(item[1]), [int(i) for i in item[2]]
                    g = units[gid]
                except (TypeError, ValueError, IndexError):
                    continue
                gx, gy = float(g.x), float(g.y)
                foe = getattr(g, "foe", None)
                at = self._pos.get(int(foe.id)) if foe is not None and hasattr(foe, "id") and int(foe.id) in ids else None
                if at is None:
                    near = [self._pos[i] for i in ids if i in self._pos]
                    at = min(near, key=lambda p: (p[0] - gx) ** 2 + (p[1] - gy) ** 2) if near else None
                if at is None and foe is not None and hasattr(foe, "x"):
                    at = (float(foe.x), float(foe.y))
                if at is None:
                    continue
                dx, dy = at[0] - gx, at[1] - gy
                n = math.hypot(dx, dy) or 1.0
                roll = _num(g.stats, "log_roll")
                logs.append([gid, _r2(at[0]), _r2(at[1]), _r2(at[0] + dx / n * roll), _r2(at[1] + dy / n * roll), *ids])
            self._n_glogs = len(done)
        return stages, zaps, logs

    def _th19(self, w, woke: list) -> list:
        """What town hall 19 adds to a frame: spikes a spiky tower sent back
        (World.spikes); a spiky tower that woke this tick goes in `woke` ("aw")."""
        tick = _last_tick(w)
        for b in self._spiky:
            start = int(_num(b, "spiky_from", -1))
            if b.id not in self._awake and 0 <= start <= tick and _alive(b):
                self._awake.add(b.id)
                woke.append(int(b.id))
        spikes = []
        done = getattr(w, "spikes", None)
        if isinstance(done, list):
            for item in done[self._n_spikes:]:
                try:
                    spikes.append([int(item[1]), int(item[2]), round(float(item[3]), 1)])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_spikes = len(done)
        return spikes

    def _heal_chains(self, w) -> list:
        """The druids that healed this tick and the units each heal reached,
        from the sim's own list (World.heal_chains). Without it: his patient,
        then each time the nearest unit within his bounce of the one before
        whose hit points rose since the last frame."""
        healed = getattr(w, "heal_chains", None)
        if isinstance(healed, list):
            out = []
            for item in healed[self._n_heals:]:
                try:
                    ids = [int(i) for i in item[2]]
                except (TypeError, ValueError, IndexError):
                    continue
                if ids:
                    out.append([int(item[1]), *ids])
            self._n_heals = len(healed)
            return out
        out = []
        for t in w.troops:
            st = t.stats
            if _num(st, "heal_chain") <= 0 or not _alive(t) or not _hit_now(t, w):
                continue
            patient = getattr(t, "patient", None)
            if patient is None or not hasattr(patient, "id"):
                continue
            chain, last = [int(patient.id)], patient
            r2 = _num(st, "heal_bounce") ** 2
            while len(chain) < int(_num(st, "heal_chain")):
                best, best_d = None, r2 + 1e-9
                for u in w.troops:
                    if u.id in chain or u is t or not _alive(u):
                        continue
                    before = self._hp_kept.get(u.id)
                    if before is None or _hp_fraction(u) <= before:
                        continue
                    d = (u.x - last.x) ** 2 + (u.y - last.y) ** 2
                    if d <= best_d:
                        best, best_d = u, d
                if best is None:
                    break
                chain.append(int(best.id))
                last = best
            out.append([int(t.id), *chain])
        return out

    def _bolts(self, w) -> tuple[list, list]:
        """Electro dragon bolts since the last frame, from the sim's own lists:
        the buildings each hit went through ([dragon id, building id, ...])
        and where the bolts of a falling dragon landed ([dragon id, x, y])."""
        chains, bolts = [], []
        hits = getattr(w, "chain_hits", None)
        if isinstance(hits, list):
            for item in hits[self._n_chains:]:
                try:
                    chains.append([int(item[1]), *(int(i) for i in item[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_chains = len(hits)
        landed = getattr(w, "death_bolts", None)
        if isinstance(landed, list):
            for item in landed[self._n_bolts:]:
                try:
                    bolts.append([int(item[1]), _r2(item[2]), _r2(item[3])])
                except (TypeError, ValueError, IndexError):
                    continue
            self._n_bolts = len(landed)
        return chains, bolts

    def _tangles(self, w) -> list:
        """Buildings an overgrowth spell tangled (or tangled for longer) since
        the last frame: [id, frames they stay tangled from this one]. Only
        looked for when the sim says something changed (World.overgrowths) or
        an overgrowth spell was cast."""
        count = _num(w, "overgrowths", 0.0)
        if count == self._overgrowths and not self._grow_cast:
            return []
        self._overgrowths, self._grow_cast = count, False
        tick, out = _last_tick(w), []
        for b in w.buildings:
            until = int(_num(b, "grown_until"))
            if until > tick and getattr(b, "hidden", False) and self._tangled.get(b.id) != until:
                self._tangled[b.id] = until
                out.append([int(b.id), until - tick])
        return out

    def _siege_breaks(self, w, deaths: list) -> None:
        """Mark the siege machines among this tick's deaths that broke apart
        (at their goal, opened, or a siege barracks whose time ran out)
        rather than being destroyed, as the sim lists them (World.siege_breaks)."""
        breaks = getattr(w, "siege_breaks", None)
        if not isinstance(breaks, list):
            return
        ids = set()
        for item in breaks[self._n_breaks:]:
            try:
                ids.add(int(item[1]))
            except (TypeError, ValueError, IndexError):
                continue
        self._n_breaks = len(breaks)
        for d in deaths:
            if d[0] in ids:
                d[3] |= DEATH_BROKE

    def _throws(self, w) -> tuple[list, list]:
        """Seeking shields thrown and logs launched since the last frame, from
        the sim's own lists: [champion id, kind, id, kind, id, ...] (kind 0 a
        building, 1 a unit of the base) and [launcher id, x, y, building id, ...]."""
        shields, logs = [], []
        hits = getattr(w, "shield_hits", None)
        if isinstance(hits, list):
            for item in hits[self._n_shields:]:
                try:
                    row = [int(item[1])]
                    for kind, i in item[2]:
                        row += [SHIELD_BUILDING if kind == "building" else SHIELD_UNIT, int(i)]
                except (TypeError, ValueError, IndexError):
                    continue
                shields.append(row)
            self._n_shields = len(hits)
        rolled = getattr(w, "logs", None)
        if isinstance(rolled, list):
            for item in rolled[self._n_logs:]:
                try:
                    t = w.troops[int(item[1])]
                    logs.append([int(item[1]), _r2(t.x), _r2(t.y), *(int(i) for i in item[2])])
                except (TypeError, ValueError, IndexError, AttributeError):
                    continue
            self._n_logs = len(rolled)
        return shields, logs

    def replay(self, label: str, seed: int = 0, result: dict | None = None) -> dict:
        """Everything recorded so far as a replay dict (see the module docstring)."""
        w = self.w
        res = {
            "destruction": float(w.destruction), "stars": int(w.stars),
            "th_destroyed": bool(getattr(w, "town_hall_destroyed", False)), "time": float(w.time),
        }
        res.update(result or {})
        static = _static(w, self.troop_types, self.troop_info, self._initial)
        if self.has_projectiles:
            static["projectiles"] = True
        out = {
            "label": label,
            "seed": seed,
            "static": static,
            "frames": self.frames,
            "deploys": self.deploys,
            "spells": self.spells,
            "result": res,
        }
        # Optional lists: only there when the attack had any.
        for key, items in (("abilities", self.abilities), ("summons", self.summons), ("defenders", self.defenders),
                           ("revives", self.revives)):
            if items:
                out[key] = items
        return out


_Recorder = Recorder  # the name it had before it was public


def _env_troop_types() -> list[str]:
    try:
        from . import env as env_module
        return list(getattr(env_module, "TROOP_TYPES", []))
    except Exception:
        return []


def record_episode(env, agent, seed: int, label: str) -> dict:
    """Play one attack with `agent` and return it as a replay dict."""
    env.reset(seed=seed)
    if hasattr(agent, "_waits"):
        agent._waits, agent._phase_done = 0, False
    rec = Recorder(env.world)
    rec(env.world)  # frame 0: before anything happens
    env.on_tick = rec
    info: dict = {}
    try:
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(agent.act(env))
            done = bool(terminated or truncated)
    finally:
        env.on_tick = None
    result = {}
    for key, cast in (("destruction", float), ("stars", int), ("th_destroyed", bool), ("time", float)):
        if key in info:
            result[key] = cast(info[key])
    return rec.replay(label, seed, result)


# ---------------------------------------------------------------- packing
# A replay written into a page is packed: every frame holds only what differs
# from the frame before. Nothing is rounded or dropped, so unpacking gives the
# same replay back. In a packed frame:
#
#   "t", "d", "s"       left out when "t" is a tenth of a second after the
#                       frame before and "d", "s" are unchanged
#   "b", "fd", "ft"     left out when empty
#   "sh"                left out when the same as in the frame before
#   "tr", "df"          only the rows that are new or changed, without the
#                       trailing values that are -1, -1, 0 ("tr") or -1, 0 ("df")
#   "tx", "dx"          ids of the "tr" / "df" rows that are gone
#   "pj"                a shot's kind, splash and start only in its first row
#
# The JavaScript half is unpackReplay in web/replay_logic.js.

_ROWS = {"tr": ("tx", 8, (-1, -1, 0)), "df": ("dx", 7, (-1, 0))}
_ALWAYS = ("t", "d", "s", "b", "tr", "sh", "fd", "ft")
_PACK_KEYS = {"tx", "dx"}


def _next_tenth(t: float) -> float:
    return (round(t * 10) + 1) / 10


def _packable(replay) -> bool:
    """Can this replay be packed and unpacked without changing it?"""
    if not isinstance(replay, dict) or replay.get("packed"):
        return False
    frames = replay.get("frames")
    if not isinstance(frames, list):
        return False
    for f in frames:
        if not isinstance(f, dict) or any(k not in f for k in _ALWAYS) or _PACK_KEYS & f.keys():
            return False
        for key, (_, width, _) in _ROWS.items():
            rows = f.get(key)
            if rows is None:
                continue
            if not rows and key not in _ALWAYS:
                return False              # an empty optional record could not be told from a missing one
            last = None
            for row in rows:
                # Rows of the expected width, in ascending order of id.
                if len(row) != width or isinstance(row[0], bool) or not isinstance(row[0], int):
                    return False
                if last is not None and row[0] <= last:
                    return False
                last = row[0]
        shots = f.get("pj")
        if shots is not None and (not shots or any(len(row) < 6 for row in shots)):
            return False
    return True


def _short(v):
    """A whole number written as an int (1.0 and 1 are the same value in JSON terms)."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


def pack_replay(replay: dict) -> dict:
    """The replay with its frames packed (see above), marked "packed": 1. A
    replay that is already packed, or that does not have the usual shape (one
    written by an older recorder), is returned as it is."""
    if not _packable(replay):
        return replay
    frames = []
    prev_rows: dict[str, dict] = {key: {} for key in _ROWS}
    prev_t = prev_d = prev_s = None
    prev_sh: list = []
    shots: dict = {}
    for f in replay["frames"]:
        g = {}
        if prev_t is None or _next_tenth(prev_t) != f["t"]:
            g["t"] = f["t"]
        if f["d"] != prev_d:
            g["d"] = f["d"]
        if f["s"] != prev_s:
            g["s"] = f["s"]
        prev_t, prev_d, prev_s = f["t"], f["d"], f["s"]
        for key in ("b", "fd", "ft"):
            if f[key]:
                g[key] = f[key]
        if f["sh"] != prev_sh:
            g["sh"] = f["sh"]
        prev_sh = f["sh"]
        for key, (gone_key, _, defaults) in _ROWS.items():
            before, now, changed = prev_rows[key], {}, []
            for row in f.get(key, ()):
                now[row[0]] = row
                if before.get(row[0]) != row:
                    short = [_short(v) for v in row]
                    for default in reversed(defaults):
                        if short[-1] != default:
                            break
                        short.pop()
                    changed.append(short)
            gone = [i for i in before if i not in now]
            if changed:
                g[key] = changed
            if gone:
                g[gone_key] = gone
            prev_rows[key] = now
        if "pj" in f:
            rows = []
            for row in f["pj"]:
                if shots.get(row[0]) == row[5:]:
                    rows.append([_short(v) for v in row[:5]])
                else:
                    shots[row[0]] = row[5:]
                    rows.append([_short(v) for v in row])
            g["pj"] = rows
        for key, value in f.items():
            if key not in _ALWAYS and key not in _ROWS and key != "pj":
                g[key] = value
        frames.append(g)
    out = dict(replay)
    out["frames"] = frames
    out["packed"] = 1
    return out


def unpack_replay(replay: dict) -> dict:
    """The inverse of pack_replay. A replay that is not packed is returned as it is.
    (Rows that did not change are the same list in consecutive frames.)"""
    if not isinstance(replay, dict) or not replay.get("packed"):
        return replay
    frames = []
    rows_now: dict[str, dict] = {key: {} for key in _ROWS}
    t = d = s = None
    sh: list = []
    shots: dict = {}
    for g in replay["frames"]:
        t = g["t"] if "t" in g else _next_tenth(t)
        d = g.get("d", d)
        s = g.get("s", s)
        sh = g.get("sh", sh)
        f = {"t": t, "d": d, "s": s, "sh": sh, "b": g.get("b", []), "fd": g.get("fd", []), "ft": g.get("ft", [])}
        for key, (gone_key, width, defaults) in _ROWS.items():
            cur = rows_now[key]
            for i in g.get(gone_key, ()):
                cur.pop(i, None)
            for row in g.get(key, ()):
                cur[row[0]] = list(row) + list(defaults[len(row) - width:] if len(row) < width else ())
            if cur or key in _ALWAYS:
                f[key] = [cur[i] for i in sorted(cur)]
        if "pj" in g:
            rows = []
            for row in g["pj"]:
                if len(row) > 5:
                    shots[row[0]] = row[5:]
                    rows.append(row)
                else:
                    rows.append(list(row) + list(shots.get(row[0], ())))
            f["pj"] = rows
        for key, value in g.items():
            if key not in f and key not in _PACK_KEYS and key not in _ROWS and key != "pj":
                f[key] = value
        frames.append(f)
    out = {k: v for k, v in replay.items() if k != "packed"}
    out["frames"] = frames
    return out


def render_viewer(replays: list[dict], pack: bool = True) -> str:
    """The viewer page as a string, with the shared drawing code and data inlined."""
    html = VIEWER_TEMPLATE.read_text()
    assert DATA_PLACEHOLDER in html
    data = [pack_replay(r) for r in replays] if pack else replays
    return inline_shared(html).replace(DATA_PLACEHOLDER, embed_json(data))


def write_viewer(replays: list[dict], out: str | Path, pack: bool = True) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_viewer(replays, pack))
    return out
