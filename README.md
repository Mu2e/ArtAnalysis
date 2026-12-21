# ArtAnalysis
This repo contains analysis modules, tools, and helper classes that work directly on art-format production output. It should not include anything used directly or indirectly in either simulation or reconstruction.


## Contents
- `CrvInference`: CRV inference modules.
- `TrkDiag`: tracker diagnostics and tuples.
- `TriggerDiag`: `TriggerMCMatch`, an analyzer (run it in an end path of a trigger job on dig files) that records, per
  trigger path, how much of the object that fired the path (KalSeed, HelixSeed, CosmicTrackSeed or CaloCluster)
  came from the MC primary particle(s). It uses only PrimaryParticle, StrawDigiMC and CaloShowerSim from the dig file and
  writes a flat tree `<module label>/events` (branches: `nprim`, `prim_*`, and per path P `trig_P`, `obj_P`, `nobj_P`,
  `nhit_P`, `nprim_P`, `nfam_P`, `best_pdg_P`, `ecl_P`, `eprim_P`, `efam_P`, plus `sel_<Path>` for selection paths).
  `obj_P` is the object type: 0 none, 1 KalSeed, 2 HelixSeed, 3 CosmicTrackSeed, 4 CaloCluster, 5 calo trigger seed,
  6 time cluster. `best_pdg_P` is the PDG code of the SimParticle with most hits in the best object. `nhit_P` is -1
  when the path did not fire and for objects that are not straw-hit objects (calorimeter clusters and seeds, time
  clusters). `ecl_P` is -1 unless the object is a calorimeter cluster, and `eprim_P`, `efam_P` are -1 unless the object is a
  calorimeter cluster, and also without `caloShowerSimTag`. Mismatched inputs
  (primaries and straw hits in different SimParticle collections, a straw hit that does not match its StrawDigiMC,
  a missing selection path or trigger path modules) throw. The module must run in the job that runs the trigger paths.
  Example job: `TriggerDiag/fcl/TriggerMCMatchTest.fcl`.
