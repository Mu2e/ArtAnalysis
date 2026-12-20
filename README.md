# ArtAnalysis
This repo contains analysis modules, tools, and helper classes that work directly on art-format production output. It should not include anything used directly or indirectly in either simulation or reconstruction.


## Contents
- `CrvInference`: CRV inference modules.
- `TrkDiag`: tracker diagnostics and tuples.
- `TriggerDiag`: `TriggerMCMatch`, an analyzer (run it in an end path of a trigger job on dig files) that records, per
  trigger path, how much of the object that fired the path (KalSeed, HelixSeed, CosmicTrackSeed or CaloCluster)
  came from the MC primary particle(s). It uses only PrimaryParticle, StrawDigiMC and CaloShowerSim from the dig file and
  writes a flat tree `<module label>/events` (branches: `nprim`, `prim_*`, and per path P `trig_P`, `obj_P`, `nobj_P`,
  `nhit_P`, `nprim_P`, `nfam_P`, `ecl_P`, `eprim_P`, `efam_P`, plus `sel_<Path>` for selection paths).
  Example job: `TriggerDiag/fcl/TriggerMCMatchTest.fcl`.
