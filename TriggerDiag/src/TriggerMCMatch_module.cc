// Match the objects that fired trigger paths to the simulated primary particle(s).
//
// For every event the module records, for each requested trigger path, whether the path fired and
// how much of the trigger object (KalSeed, HelixSeed, CosmicTrackSeed or CaloCluster) that fired it
// came from the primary SimParticle(s).  Only digitization-level MC (PrimaryParticle, StrawDigiMC,
// CaloShowerSim) is used, so no MC producers are needed in the trigger path.  The output is a flat
// tree "<module label>/events"; the tree layout is documented in the ArtAnalysis README.
//
// This is an analyzer: run it in an end path.
#include "art/Framework/Core/EDAnalyzer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art/Framework/Services/System/TriggerNamesService.h"
#include "art_root_io/TFileService.h"
#include "canvas/Persistency/Common/TriggerResults.h"
#include "canvas/Utilities/InputTag.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/OptionalAtom.h"
#include "fhiclcpp/types/Sequence.h"
#include "fhiclcpp/types/Table.h"

#include "Offline/MCDataProducts/inc/CaloShowerSim.hh"
#include "Offline/MCDataProducts/inc/PrimaryParticle.hh"
#include "Offline/MCDataProducts/inc/SimParticle.hh"
#include "Offline/MCDataProducts/inc/StrawDigiMC.hh"
#include "Offline/MCDataProducts/inc/StrawGasStep.hh"
#include "Offline/Mu2eUtilities/inc/TriggerResultsNavigator.hh"
#include "Offline/RecoDataProducts/inc/CaloCluster.hh"
#include "Offline/RecoDataProducts/inc/CaloHit.hh"
#include "Offline/RecoDataProducts/inc/ComboHit.hh"
#include "Offline/RecoDataProducts/inc/CosmicTrackSeed.hh"
#include "Offline/RecoDataProducts/inc/HelixSeed.hh"
#include "Offline/RecoDataProducts/inc/KalSeed.hh"
#include "Offline/RecoDataProducts/inc/StrawHitFlag.hh"
#include "Offline/RecoDataProducts/inc/TriggerInfo.hh"

#include "TTree.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace mu2e {

  class TriggerMCMatch : public art::EDAnalyzer {
  public:
    struct Config {
      using Name = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<art::InputTag> primaryParticleTag{Name("primaryParticleTag"), Comment("PrimaryParticle product")};
      fhicl::Atom<art::InputTag> strawDigiMCTag{Name("strawDigiMCTag"), Comment("StrawDigiMCCollection product")};
      fhicl::OptionalAtom<art::InputTag> caloShowerSimTag{Name("caloShowerSimTag"), Comment("CaloShowerSimCollection; if absent calo MC energies are -1")};
      fhicl::Sequence<std::string> triggerPaths{Name("triggerPaths"), Comment("trigger paths (of the TriggerResults of the current process) to evaluate")};
      fhicl::Sequence<std::string> selectionPaths{Name("selectionPaths"), Comment("\"Process:Path\" entries of earlier-process TriggerResults, recorded as sel_<Path>"), std::vector<std::string>()};
      fhicl::Atom<bool> activeHitsOnly{Name("activeHitsOnly"), Comment("KalSeed: count only active TrkStrawHitSeeds"), true};
    };
    using Parameters = art::EDAnalyzer::Table<Config>;
    explicit TriggerMCMatch(const Parameters& conf);
    void analyze(const art::Event& event) override;
    void endJob() override;

  private:
    // object types (obj_P)
    enum ObjType { none = 0, kal = 1, helix = 2, cosmic = 3, calo = 4, caloseed = 5, timeclu = 6 };
    struct Counts { int nhit = 0, nprim = 0, nfam = 0; std::map<art::Ptr<SimParticle>,int> bysp; };
    struct PathBr {
      Bool_t trig = false;
      Int_t obj = 0, nobj = 0, nhit = -1, nprim = 0, nfam = 0, bestPdg = 0; // bestPdg: debug, pdg of the SimParticle owning most hits of the best object
      Float_t ecl = -1, eprim = -1, efam = -1;
      void reset() { *this = PathBr(); }
    };
    struct SelBr { Bool_t sel = false; };

    art::InputTag _ppTag, _sdmcTag, _csimTag;
    bool _haveCalo;
    std::vector<std::string> _paths;
    std::vector<std::pair<std::string,std::string>> _selPaths; // process, path
    bool _activeOnly;

    // per-event truth
    std::set<art::Ptr<SimParticle>> _prim;
    std::map<art::Ptr<SimParticle>, bool> _famCache;
    const StrawDigiMCCollection* _sdmc = nullptr;
    std::map<int, std::pair<double,double>> _crystalE; // crystalID -> (primary, family) energy

    // summary counters
    long _nevents = 0, _nhits = 0;

    // tree
    TTree* _tree = nullptr;
    Int_t _run, _subrun, _event, _nprim, _primNsh, _primNshFam, _primPdg;
    Float_t _primP, _primPz, _primCaloE, _primCaloEFam;
    std::vector<PathBr> _pbr;
    std::vector<SelBr> _sbr;

    bool isPrimary(art::Ptr<SimParticle> const& sp) const { return sp.isNonnull() && _prim.count(sp) > 0; }
    bool isFamily(art::Ptr<SimParticle> const& sp);
    // classify one straw hit given its StrawDigiMC index and StrawId
    void countHit(size_t idigi, StrawId const& sid, Counts& c);
    Counts countKalSeed(KalSeed const& ks);
    Counts countComboHits(ComboHitCollection const& chc);
    void fillCaloE(art::Event const& event);
    void fillTruth();
  };

  TriggerMCMatch::TriggerMCMatch(const Parameters& conf) :
    art::EDAnalyzer(conf),
    _ppTag(conf().primaryParticleTag()),
    _sdmcTag(conf().strawDigiMCTag()),
    _haveCalo(false),
    _paths(conf().triggerPaths()),
    _activeOnly(conf().activeHitsOnly())
  {
    _haveCalo = conf().caloShowerSimTag(_csimTag);
    for (auto const& s : conf().selectionPaths()) {
      auto pos = s.find(':');
      if (pos == std::string::npos || pos == 0 || pos + 1 >= s.size())
        throw cet::exception("CONFIG") << "TriggerMCMatch: selectionPaths entry \"" << s << "\" must be \"Process:Path\"\n";
      auto path = s.substr(pos+1);
      for (auto const& sp : _selPaths)
        if (sp.second == path) throw cet::exception("CONFIG") << "TriggerMCMatch: selectionPaths has more than one entry for path \"" << path << "\", which would give duplicate sel_" << path << " branches\n";
      _selPaths.emplace_back(s.substr(0,pos), path);
    }
    _pbr.resize(_paths.size());
    _sbr.resize(_selPaths.size());

    art::ServiceHandle<art::TFileService> tfs;
    _tree = tfs->make<TTree>("events", "trigger objects matched to MC primaries");
    _tree->Branch("run", &_run, "run/I");
    _tree->Branch("subrun", &_subrun, "subrun/I");
    _tree->Branch("event", &_event, "event/I");
    _tree->Branch("nprim", &_nprim, "nprim/I");
    _tree->Branch("prim_nsh", &_primNsh, "prim_nsh/I");
    _tree->Branch("prim_nsh_fam", &_primNshFam, "prim_nsh_fam/I");
    _tree->Branch("prim_pdg", &_primPdg, "prim_pdg/I");
    _tree->Branch("prim_p", &_primP, "prim_p/F");
    _tree->Branch("prim_pz", &_primPz, "prim_pz/F");
    _tree->Branch("prim_calo_e", &_primCaloE, "prim_calo_e/F");
    _tree->Branch("prim_calo_e_fam", &_primCaloEFam, "prim_calo_e_fam/F");
    for (size_t i = 0; i < _paths.size(); ++i) {
      auto const& p = _paths[i];
      auto& b = _pbr[i];
      _tree->Branch(("trig_" + p).c_str(), &b.trig, ("trig_" + p + "/O").c_str());
      _tree->Branch(("obj_" + p).c_str(), &b.obj, ("obj_" + p + "/I").c_str());
      _tree->Branch(("nobj_" + p).c_str(), &b.nobj, ("nobj_" + p + "/I").c_str());
      _tree->Branch(("nhit_" + p).c_str(), &b.nhit, ("nhit_" + p + "/I").c_str());
      _tree->Branch(("nprim_" + p).c_str(), &b.nprim, ("nprim_" + p + "/I").c_str());
      _tree->Branch(("nfam_" + p).c_str(), &b.nfam, ("nfam_" + p + "/I").c_str());
      _tree->Branch(("best_pdg_" + p).c_str(), &b.bestPdg, ("best_pdg_" + p + "/I").c_str());
      _tree->Branch(("ecl_" + p).c_str(), &b.ecl, ("ecl_" + p + "/F").c_str());
      _tree->Branch(("eprim_" + p).c_str(), &b.eprim, ("eprim_" + p + "/F").c_str());
      _tree->Branch(("efam_" + p).c_str(), &b.efam, ("efam_" + p + "/F").c_str());
    }
    for (size_t i = 0; i < _selPaths.size(); ++i) {
      auto n = "sel_" + _selPaths[i].second;
      _tree->Branch(n.c_str(), &_sbr[i].sel, (n + "/O").c_str());
    }
  }

  bool TriggerMCMatch::isFamily(art::Ptr<SimParticle> const& sp) {
    if (sp.isNull()) return false;
    auto it = _famCache.find(sp);
    if (it != _famCache.end()) return it->second;
    bool fam = false;
    art::Ptr<SimParticle> cur = sp;
    for (int depth = 0; cur.isNonnull() && depth < 10000; ++depth) {
      if (_prim.count(cur)) { fam = true; break; }
      auto const& par = cur->parent();
      if (par.isNull() || par == cur) break;
      cur = par;
    }
    _famCache[sp] = fam;
    return fam;
  }

  void TriggerMCMatch::countHit(size_t idigi, StrawId const& sid, Counts& c) {
    ++_nhits;
    if (idigi >= _sdmc->size() || !((*_sdmc)[idigi].strawId() == sid))
      throw cet::exception("DATA") << "TriggerMCMatch: trigger straw hit " << idigi << " (straw " << sid << ") does not match the StrawDigiMC in " << _sdmcTag << "\n";
    ++c.nhit;
    auto const& sgs = (*_sdmc)[idigi].earlyStrawGasStep();
    if (sgs.isNull()) return;
    auto const& sp = sgs->simParticle();
    ++c.bysp[sp];
    if (isPrimary(sp)) ++c.nprim;
    if (isFamily(sp)) ++c.nfam;
  }

  TriggerMCMatch::Counts TriggerMCMatch::countKalSeed(KalSeed const& ks) {
    Counts c;
    for (auto const& h : ks.hits()) {
      if (_activeOnly && !h.flag().hasAllProperties(StrawHitFlag::active)) continue;
      countHit(h.index(), h.strawId(), c);
    }
    return c;
  }

  // Resolve a (possibly nested) ComboHitCollection to straw hits through its parent chain.  The
  // straw-level collection that comes back holds, for each straw hit, the digi index in index(0).
  TriggerMCMatch::Counts TriggerMCMatch::countComboHits(ComboHitCollection const& chc) {
    Counts c;
    ComboHitCollection::SHIV shids;
    for (size_t i = 0; i < chc.size(); ++i) {
      shids.clear();
      ComboHitCollection const* rc = chc.fillStrawHitIndices(i, shids);
      for (auto sh : shids) {
        auto const& ch = (*rc)[sh];
        countHit(ch.index(0), ch.strawId(), c);
      }
    }
    return c;
  }

  void TriggerMCMatch::fillCaloE(art::Event const& event) {
    _crystalE.clear();
    if (!_haveCalo) return;
    auto h = event.getValidHandle<CaloShowerSimCollection>(_csimTag);
    for (auto const& s : *h) {
      auto const& sp = s.sim();
      bool p = isPrimary(sp), f = isFamily(sp);
      if (!p && !f) continue;
      auto& e = _crystalE[s.crystalID()];
      if (p) e.first += s.energyDep();
      if (f) e.second += s.energyDep();
    }
  }

  void TriggerMCMatch::fillTruth() {
    _nprim = _prim.size();
    _primNsh = _primNshFam = 0;
    _primPdg = 0; _primP = _primPz = 0;
    // hits per primary and the earliest gas step of each
    std::map<art::Ptr<SimParticle>, std::pair<int, art::Ptr<StrawGasStep>>> perPrim;
    for (auto const& d : *_sdmc) {
      auto const& sgs = d.earlyStrawGasStep();
      if (sgs.isNull()) continue;
      auto const& sp = sgs->simParticle();
      if (isPrimary(sp)) {
        ++_primNsh;
        auto& e = perPrim[sp];
        ++e.first;
        if (e.second.isNull() || sgs->time() < e.second->time()) e.second = sgs;
      }
      if (isFamily(sp)) ++_primNshFam;
    }
    int best = 0;
    for (auto const& kv : perPrim) {
      if (kv.second.first > best) {
        best = kv.second.first;
        _primPdg = kv.first->pdgId();
        _primP = kv.second.second->momentum().R();
        _primPz = kv.second.second->momentum().Z();
      }
    }
    _primCaloE = _primCaloEFam = -1;
    if (_haveCalo) {
      _primCaloE = _primCaloEFam = 0;
      for (auto const& kv : _crystalE) { _primCaloE += kv.second.first; _primCaloEFam += kv.second.second; }
    }
  }

  void TriggerMCMatch::analyze(const art::Event& event) {
    ++_nevents;
    _run = event.run(); _subrun = event.subRun(); _event = event.event();

    // primaries (a missing product throws; an empty one, e.g. cosmics, means nothing matches the primary)
    _prim.clear(); _famCache.clear();
    auto ppH = event.getValidHandle<PrimaryParticle>(_ppTag);
    for (auto const& sp : ppH->primarySimParticles()) if (sp.isNonnull()) _prim.insert(sp);
    _sdmc = event.getValidHandle<StrawDigiMCCollection>(_sdmcTag).product();
    // the primaries must point into the same SimParticle collection as the straw hits, or nothing matches
    if (!_prim.empty()) {
      for (auto const& d : *_sdmc) {
        auto const& sgs = d.earlyStrawGasStep();
        if (sgs.isNull()) continue;
        if (sgs->simParticle().id() != _prim.begin()->id())
          throw cet::exception("CONFIG") << "TriggerMCMatch: " << _ppTag << " and " << _sdmcTag
                                         << " refer to different SimParticle collections\n";
        break;
      }
    }
    fillCaloE(event);
    fillTruth();

    // trigger results
    art::ServiceHandle<art::TriggerNamesService> tns;
    const std::string process = tns->getProcessName();
    auto trH = event.getValidHandle<art::TriggerResults>(art::InputTag("TriggerResults", "", process));
    TriggerResultsNavigator nav(trH.product());

    for (size_t ip = 0; ip < _paths.size(); ++ip) {
      auto const& path = _paths[ip];
      auto& b = _pbr[ip];
      b.reset();
      if (!nav.validPath(path)) throw cet::exception("CONFIG") << "TriggerMCMatch: path " << path << " is not in TriggerResults of process " << process << "\n";
      b.trig = nav.accepted(path);
      if (!b.trig) continue;

      // TriggerInfo of the last module in the path that produced one
      const TriggerInfo* ti = nullptr;
      auto mods = tns->getTrigPathModules(path);
      if (mods.empty()) throw cet::exception("CONFIG") << "TriggerMCMatch: no modules found for path " << path << " of process " << process << "\n";
      for (auto it = mods.rbegin(); it != mods.rend() && !ti; ++it) {
        auto h = event.getHandle<TriggerInfo>(art::InputTag(*it, "", process));
        if (h.isValid()) ti = h.product();
      }
      if (!ti) continue;

      if (!ti->tracks().empty() || !ti->helixes().empty() || !ti->cosmics().empty()) {
        // straw-hit objects: best = most nfam, then nprim, then nhit
        Counts best; bool have = false;
        auto consider = [&](Counts const& c) {
          if (!have || std::make_tuple(c.nfam, c.nprim, c.nhit) > std::make_tuple(best.nfam, best.nprim, best.nhit)) { best = c; have = true; }
        };
        if (!ti->tracks().empty()) {
          b.obj = kal; b.nobj = ti->tracks().size();
          for (auto const& p : ti->tracks()) if (p.isNonnull()) consider(countKalSeed(*p));
        } else if (!ti->helixes().empty()) {
          b.obj = helix; b.nobj = ti->helixes().size();
          for (auto const& p : ti->helixes()) if (p.isNonnull()) consider(countComboHits(p->hits()));
        } else {
          b.obj = cosmic; b.nobj = ti->cosmics().size();
          for (auto const& p : ti->cosmics()) if (p.isNonnull()) consider(countComboHits(p->hits()));
        }
        if (have) {
          b.nhit = best.nhit; b.nprim = best.nprim; b.nfam = best.nfam;
          int nmax = 0;
          for (auto const& kv : best.bysp) if (kv.second > nmax && kv.first.isNonnull()) { nmax = kv.second; b.bestPdg = kv.first->pdgId(); }
        }
        else b.nhit = 0;
      } else if (!ti->caloClusters().empty()) {
        b.obj = calo; b.nobj = ti->caloClusters().size();
        b.nhit = -1; b.nprim = b.nfam = 0;
        double bestFam = -2, bestPrim = 0; float ecl = -1;
        for (auto const& p : ti->caloClusters()) {
          if (p.isNull()) continue;
          double ep = 0, ef = 0;
          std::set<int> crys;
          for (auto const& hp : p->caloHitsPtrVector()) crys.insert(hp->crystalID());
          if (_haveCalo) {
            for (int c : crys) { auto it = _crystalE.find(c); if (it != _crystalE.end()) { ep += it->second.first; ef += it->second.second; } }
          }
          if (ef > bestFam) { bestFam = ef; bestPrim = ep; ecl = p->energyDep(); }
        }
        b.ecl = ecl;
        if (_haveCalo) { b.efam = std::max(bestFam, 0.0); b.eprim = bestPrim; }
      } else if (!ti->caloTrigSeeds().empty()) {
        b.obj = caloseed; b.nobj = ti->caloTrigSeeds().size();
      } else if (!ti->hitClusters().empty()) {
        b.obj = timeclu; b.nobj = ti->hitClusters().size();
      }
    }

    for (size_t is = 0; is < _selPaths.size(); ++is) {
      _sbr[is].sel = false;
      auto h = event.getHandle<art::TriggerResults>(art::InputTag("TriggerResults", "", _selPaths[is].first));
      if (!h.isValid()) throw cet::exception("CONFIG") << "TriggerMCMatch: no TriggerResults from process " << _selPaths[is].first << " for selection path " << _selPaths[is].second << "\n";
      TriggerResultsNavigator snav(h.product());
      if (!snav.validPath(_selPaths[is].second)) throw cet::exception("CONFIG") << "TriggerMCMatch: selection path " << _selPaths[is].second << " is not in TriggerResults of process " << _selPaths[is].first << "\n";
      _sbr[is].sel = snav.accepted(_selPaths[is].second);
    }
    _tree->Fill();
  }

  void TriggerMCMatch::endJob() {
    std::cout << "TriggerMCMatch summary: events " << _nevents << " hits " << _nhits << std::endl;
  }

}
DEFINE_ART_MODULE(mu2e::TriggerMCMatch)
