#!/usr/bin/env python3
"""Table of internal spell names for heroes whose event names do not carry the ability key.
Each pattern is a regular expression. It is searched in the event name and the search ignores case.
build_slots.py imports INTERNAL_SPELL_PATTERNS and accepts a result when exactly one key matches.
This module reads no files and writes no files."""

INTERNAL_SPELL_PATTERNS: dict[str, dict[str, list[str]]] = {
    # Q is Pulverize, W is Headbutt and R is Unbreakable Will. An older name of R is Ferocious Howl.
    "Alistar":   {"Q": ["Pulverize"], "W": ["Headbutt"], "R": ["FerociousHowl", "UnbreakableWill"]},
    "Amumu":     {"Q": ["BandageToss"], "W": ["AuraofDespair", "Despair"],
                  "E": ["Tantrum"], "R": ["CurseoftheSadMummy"]},
    # Some event names spell the Q as FrashFrost.
    "Anivia":    {"Q": ["FlashFrost", "FrashFrost"], "W": ["Crystallize"],
                  "E": ["Frostbite"], "R": ["GlacialStorm"]},
    # Q has one name per weapon. E has no cast sound and no entry.
    "Aphelios":  {"Q": ["CalibrumQ", "SeverumQ", "GravitumQ", "InfernumQ", "CrescendumQ"]},
    # The internal name of E Hawkshot is SpiritOfTheHawk.
    "Ashe":      {"W": ["Volley"], "E": ["SpiritOfTheHawk", "Hawkshot"],
                  "R": ["EnchantedCrystalArrow"]},
    "Blitzcrank": {"Q": ["RocketGrab"], "W": ["Overdrive"], "E": ["PowerFist"],
                   "R": ["StaticField"]},
    # E is Vorpal Spikes.
    "Chogath":   {"Q": ["Rupture"], "W": ["FeralScream"], "E": ["VorpalSpikes"], "R": ["Feast"]},
    # W is Valkyrie and includes the CarpetBomb variant. E is GGun or GatlingGun.
    "Corki":     {"Q": ["PhosphorusBomb"], "W": ["Valkyrie", "CarpetBomb"],
                  "E": ["GGun", "GatlingGun"], "R": ["MissileBarrage"]},
    # Internal names are Cleave for Q Decimate, NoxianTactics for W, AxeGrabCone for E and Execute for R.
    "Darius":    {"Q": ["Cleave"], "W": ["NoxianTactics"], "E": ["AxeGrabCone", "Apprehend"],
                  "R": ["Execute"]},
    # Internal names are Orbs and Shield for W Pale Cascade and Teleport for E Lunar Rush.
    "Diana":     {"W": ["Orbs", "PaleCascade", "Shield"], "E": ["Teleport", "LunarRush"]},
    # Q is Spinning Axe. Internal names are Fury for W Blood Rush and DoubleShot for E Stand Aside.
    "Draven":    {"Q": ["Spinning"], "W": ["Fury"], "E": ["DoubleShot"]},
    "Elise":     {"Q": ["HumanQ", "SpiderQ"], "W": ["HumanW", "SpiderW"],
                  "E": ["HumanE", "SpiderE"]},
    # Internal names are PiercingStrike for Q Urchin Strike, and Jump and TrickSlam for E Playful Trickster.
    "Fizz":      {"Q": ["PiercingStrike", "UrchinStrike"], "E": ["Jump", "TrickSlam"]},
    # W is SmokeGrenade. Internal names are GravesMove for E Quickdraw and ChargeShot for R Collateral Damage.
    "Graves":    {"W": ["SmokeGrenade"], "E": ["GravesMove", "Quickdraw"], "R": ["ChargeShot"]},
    # Internal names are RapidSlash for Q Rampage, Ramp for E Devastating Charge and Ult for R. The E pattern does not match Rampage.
    "Hecarim":   {"Q": ["RapidSlash", "Rampage"], "E": [r"Ramp(?!age)"], "R": [r"Ult"]},
    "Janna":     {"Q": ["HowlingGale"], "W": ["SowTheWind", "Zephyr"],
                  "E": ["EyeOfTheStorm"], "R": ["ReapTheWhirlwind", "Monsoon"]},
    "JarvanIV":  {"Q": ["DragonStrike"], "W": ["GoldenAegis"], "E": ["DemacianStandard"],
                  "R": ["Cataclysm"]},
    # The hero has two forms. Q is ToTheSkies in hammer form and ShockBlast in cannon form. W is StaticField in hammer form and HyperCharge in cannon form. R switches form.
    "Jayce":     {"Q": ["ToTheSkies", "ShockBlast"], "W": ["StaticField", "HyperCharge"],
                  # E is ThunderingBlow in hammer form and AccelerationGate or Accelerator in cannon form.
                  "E": ["ThunderingBlow", "AccelerationGate", "Accelerator"],
                  "R": ["StanceGtH", "StanceHtG"]},
    # Q Pierce uses the internal name MysticShot. E Rend uses the internal name Expunge.
    "Kalista":   {"Q": ["MysticShot", "Pierce"], "E": ["Expunge", "Rend"]},
    # The internal name of E Inspire is SolKimShield.
    "Karma":     {"W": ["SpiritBind", "FocusedResolve"], "E": ["SolKimShield", "Inspire"],
                  "R": ["Mantra"]},
    # The internal name of R Requiem is FallenOne.
    "Karthus":   {"Q": ["LayWaste"], "W": ["WallOfPain"], "E": ["Defile"],
                  "R": ["FallenOne", "Requiem"]},
    # The internal name of Q Null Sphere is NullLance.
    "Kassadin":  {"Q": ["NullLance", "NullSphere"], "W": ["NetherBlade"],
                  "E": ["ForcePulse"], "R": ["RiftWalk"]},
    # The internal name of W Electrical Surge is BringTheLight.
    "Kennen":    {"Q": ["ShurikenHurl", "ThunderingShuriken"], "W": ["BringTheLight"],
                  "E": ["LightningRush"], "R": ["ShurikenStorm", "SlicingMaelstrom"]},
    "KogMaw":    {"W": ["BioArcaneBarrage"], "E": ["VoidOoze"], "R": ["LivingArtillery"]},
    # The internal name of W Eclipse is SolarBarrier.
    "Leona":     {"Q": ["ShieldOfDaybreak"], "W": ["SolarBarrier", "Eclipse"],
                  "E": ["ZenithBlade"], "R": ["SolarFlare"]},
    # Internal names of E Help Pix are FaerieShield and CommandPix.
    "Lulu":      {"E": ["FaerieShield", "CommandPix"]},
    # The internal name of E Lucent Singularity is LightStrikeKugel.
    "Lux":       {"Q": ["LightBinding"], "W": ["PrismaticWave"], "E": ["LightStrikeKugel"]},
    # Internal names are Cleave and Obduracy for W Thunderclap, Landslide for E Ground Slam and UFSlash for R.
    "Malphite":  {"Q": ["SeismicShard"], "W": ["Cleave", "Obduracy", "Thunderclap"],
                  "E": ["Landslide", "GroundSlam"], "R": ["UFSlash", "UnstoppableForce"]},
    "Malzahar":  {"W": ["Voidling", "VoidSwarm", "VoidGate"]},
    "MasterYi":  {"Q": ["AlphaStrike"], "W": ["Meditate"], "E": ["WujuStyle"],
                  "R": ["Highlander"]},
    # Internal names are RicochetShot for Q Double Up and ViciousStrikes for W Strut.
    "MissFortune": {"Q": ["RicochetShot", "DoubleUp"], "W": ["ViciousStrikes", "Strut"],
                    "E": ["ScatterShot", "Scattershot", "MakeItRain"]},
    # This hero is Wukong. E is Nimbus Strike. The internal name of R Cyclone is SpinToWin.
    "MonkeyKing": {"E": ["NimbusStrike", "NimbusKick", "Nimbus"], "R": ["SpinToWin", "Cyclone"]},
    # Internal names are PiercingGaze for W Titan's Wrath, SplashZone for E Riptide and GrandLine for R Depth Charge.
    "Nautilus":  {"Q": ["AnchorDrag", "DredgeLine"], "W": ["PiercingGaze"],
                  "E": ["SplashZone", "Riptide"], "R": ["GrandLine", "DepthCharge"]},
    "Nidalee":   {"Q": ["JavelinToss", "Takedown"], "W": ["Bushwhack", "Pounce"],
                  "E": ["PrimalSurge", "Swipe"], "R": ["AspectOfTheCougar"]},
    "Nocturne":  {"Q": ["Duskbringer"], "W": ["ShroudofDarkness", "ShroudOfDarkness"],
                  "E": ["UnspeakableHorror"], "R": ["Paranoia"]},
    # Event names spell the hero as Oriana. Internal names are Izuna for Q, Redact for E and DetonateCommand for R.
    "Orianna":   {"Q": ["Izuna"], "W": ["Dissonance"], "E": ["Redact", "Protect"],
                  "R": ["DetonateCommand", "Shockwave"]},
    "Rammus":    {"Q": ["PowerBall", "Powerball"], "W": ["DefensiveBallCurl"],
                  "E": ["PuncturingTaunt"]},
    # Internal names are Cleave for Q Cull the Meek, Execute for W Ruthless Predator and ReignOfTheTyrant for R Dominus.
    "Renekton":  {"Q": ["Cleave", "CullTheMeek"], "W": ["Execute", "RuthlessPredator"],
                  "E": ["SliceAndDice", "Dice"], "R": ["ReignOfTheTyrant", "Dominus"]},
    # Internal names are TriCleave for Q Broken Wings, Martyr for W Ki Burst and Feint for E Valor.
    # R Blade of the Exile uses FengShuiEngine and IzunaBlade.
    "Riven":     {"Q": ["TriCleave"], "W": ["Martyr", "KiBurst", "KiShout"],
                  "E": ["Feint", "Valor"], "R": ["FengShuiEngine", "IzunaBlade", "WindSlash"]},
    "Shaco":     {"Q": ["Deceive"], "W": ["JackInTheBox", "BoxSpell"],
                  "E": ["TwoShivPoison", "TwoShiv"], "R": ["Hallucinate"]},
    # Dragon form events DragonQ, DragonW and DragonE go to their keys. R is the transform.
    "Shyvana":   {"Q": ["DragonQ"], "W": ["DragonW"], "E": ["DragonE"],
                  "R": ["Transform", "DragonR"]},
    "Singed":    {"Q": ["PoisonTrail"], "W": ["MegaAdhesive"], "E": ["Fling"],
                  "R": ["InsanityPotion"]},
    # Internal names are Desecrate for W Frozen Domain and Pain for R Subjugate. E also matches Circle.
    "Trundle":   {"W": ["Desecrate", "FrozenDomain"], "E": ["PillarOfIce", "Pillar", "Circle"],
                  "R": ["Subjugate", "Pain"]},
    "Tryndamere": {"R": ["UndyingRage"]},
    # The internal name of E Stacked Deck is CardMasterStack. R is Destiny and Gate.
    # Q also matches SealFate, because only Q launches a missile.
    "TwistedFate": {"Q": ["WildCard", "SealFate"], "W": ["PickACard"],
                    "E": ["CardMasterStack", "CardmasterStack", "StackedDeck"],
                    "R": ["Destiny", "Gate"]},
    "Twitch":    {"Q": ["HideInShadows", "Ambush"], "W": ["VenomCask"],
                  "E": ["Expunge", "Contaminate"], "R": ["FullAutomatic", "SprayAndPray"]},
    # The internal name of R Final Hour is Inquisition.
    "Vayne":     {"Q": ["Tumble"], "W": ["SilveredBolts", "SilverBolts"], "E": ["Condemn"],
                  "R": ["FinalHour", "Inquisition"]},
    "Veigar":    {"Q": ["BalefulStrike"], "W": ["DarkMatter"], "E": ["EventHorizon"]},
    "Vladimir":  {"W": ["SanguinePool"], "R": ["Hemoplague"]},
    # Internal names are ArcanoPulse for Q, ArcaneBarrage for W Eye of Destruction, MageSpear for E Shocking Orb and LocusOfPower for R.
    "Xerath":    {"Q": ["ArcanoPulse"], "W": ["ArcaneBarrage"], "E": ["MageSpear"],
                  "R": ["LocusOfPower", "LocusPulse"]},
    "Zilean":    {"W": ["Rewind"], "E": ["TimeWarp"], "R": ["ChronoShift", "Chronoshift", "ChronoRevive"]},
}

# ---- Passive patterns ----
# Each comment gives the name of the passive.
# Most names follow the form <Hero>P_ or <Hero>P<CamelCase>. Matching ignores case,
# so each <Hero>P pattern includes an underscore or the next part of the name.
PASSIVE_SPELL_PATTERNS: dict[str, list[str]] = {
    "Alistar":   ["AlistarP_"],        # Triumphant Roar
    "Anivia":    ["Rebirth"],          # Rebirth, the egg
    "Aphelios":  ["PAluneGunSelf", "PAmmoWarning"],  # The Hitman and the Seer, weapon swap and ammo warning
    "Aurora":    ["AuroraPSpirit", "AuroraPDebuff"],  # Spirit Abjuration
    "Bard":      ["PChime", "Meep", "P_Drone"],  # Traveler's Call, chimes and meeps
    "Blitzcrank": ["ManaBarrier"],     # Mana Barrier
    "Brand":     ["P_firemark", "P_detonate"],  # Blaze, mark and detonation
    "Corki":     ["RapidReload"],      # Hextech Munitions
    "Darius":    ["HemoMax"],          # Hemorrhage at full stacks
    "DrMundo":   ["PImmunity", "PObject"],  # Goes Where He Pleases, immunity and canister
    "Gnar":      ["GnarTransform"],    # Rage Gene, transform
    "Hwei":      ["HweiP_"],           # Signature of the Visionary
    "Illaoi":    ["TentacleActive", "TentacleSpawn"],  # Prophet of an Elder God, tentacles
    "Irelia":    ["IreliaP_"],         # Ionian Fervor
    "Ivern":     ["MinionHarvest", "PCollection", "PMonsterReady", "PTimer", "PBuffTransfer"],
                                       # Friend of the Forest, camp harvest and buff transfer
    "Karthus":   ["DeathDefied"],      # Death Defied
    "Kennen":    ["MarkoftheStorm"],   # Mark of the Storm
    "Khazix":    ["PDamage"],          # Unseen Threat, bonus damage
    "Kindred":   ["KindredP_"],        # Mark of the Kindred
    "KogMaw":    ["IcathianSurprise"],  # Icathian Surprise
    "Leblanc":   ["LeBlancP_"],        # Mirror Image
    "Leona":     ["Sunlight"],         # Sunlight
    "Lillia":    ["LilliaP_"],         # Dream-Laden Bough
    "Locke":     ["LockeP_"],          # Silver Stake
    "Malphite":  ["ShieldEffect"],     # Granite Shield
    "MasterYi":  ["DoubleStrike"],     # Double Strike
    "Milio":     ["MilioP_"],          # Fired Up!
    "Naafiri":   ["PackmatePounce", "NaafiriPackmate_"],  # We Are More, packmates
    "Neeko":     ["NeekoP_"],          # Inherent Glamour
    "Nidalee":   ["Prowl"],            # Prowl
    "Nilah":     ["NilahP"],           # Joy Unending
    "Nunu":      ["BloodBoil"],        # Call of the Freljord
    "Ornn":      ["OrnnP_"],           # Living Forge
    "Quinn":     ["QuinnP_"],          # Harrier
    "RekSai":    ["RekSaiP"],          # Fury of the Xer'Sai
    "Rell":      ["RellP_"],           # Break the Mold
    "Renekton":  ["RageReady"],        # Reign of Anger, full fury
    "Rengar":    ["RengarP_", "RengarPEmp"],  # Unseen Predator
    "Rumble":    ["RumbleP_"],         # Junkyard Titan
    "Shaco":     ["ShacoP_"],          # Backstab
    "Skarner":   ["SkarnerP_"],        # Threads of Vibration
    "Sona":      ["SonaP_"],           # Power Chord
    "Swain":     ["SwainP"],           # Ravenous Flock
    "Taliyah":   ["TaliyahP"],         # Rock Surfing
    "Teemo":     ["PStealthBuff"],     # Guerrilla Warfare
    "Urgot":     ["UrgotP_"],          # Echoing Flames
    "Velkoz":    ["VelkozP"],          # Organic Deconstruction
    "Vex":       ["VexP"],             # Doom 'n Gloom
    "Volibear":  ["VolibearP"],        # The Relentless Storm
    "Yorick":    ["PSpawn"],           # Shepherd of Souls, Mist Walker spawn
    "Yuumi":     ["YuumiP"],           # Feline Friendship
    "Zaahen":    ["ZaahenP_"],         # Cultivation of War
    "Zac":       ["Bloblet", "rebirth"],  # Cell Division, bloblets and revive
    "Zed":       ["ZedPBAOE"],         # Contempt for the Weak
    "Zilean":    ["ZileanP_"],         # Time In A Bottle
}
for _champ, _pats in PASSIVE_SPELL_PATTERNS.items():
    INTERNAL_SPELL_PATTERNS.setdefault(_champ, {})["Passive"] = _pats
