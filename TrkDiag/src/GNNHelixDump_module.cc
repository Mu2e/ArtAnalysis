///////////////////////////////////////////////////////////////////////////////
// GNNHelixDump: per-event ntuple (TTree "events", in the TFileService directory of the module label)
// of the trigger-level tracker hits, the TZ time clusters, the APR / CPR (and optionally GNN) helices and
// the MC truth of the particles behind the hits, to train and evaluate machine-learning helix pattern
// recognition. It reads data products only.
//
// All positions are in detector (tracker) coordinates, mm; times in ns; momenta in MeV/c.
// Truth comes from the StrawDigiMCs: the straw-hit indices of a combo hit (fillStrawHitIndices) index the
// StrawDigiMC collection as long as no hit filtering happened; this is checked for every hit (strawId) and
// reported at the end of the job. Vectors of one block have the same length.
//
// Schema
//   Event: run, subrun, event (int); nhit (int: number of combo hits in comboHitTag); ntc, npart, napr, ncpr (int);
//     trig_<path> (int 0/1 per path of triggerPaths); hasTC, hasApr, hasCpr (bool: collection present).
//   Hits (h_*; all combo hits, or only those in a TZ cluster if onlyTCHits):
//     h_x h_y h_z h_t h_tcorr (float: pos(), time(), correctedTime());
//     h_edep h_ures h_vres h_tres h_wdist h_ux h_uy h_qual (float: energyDep, wireRes, transRes, timeRes, wireDist,
//       wire direction uDir2D, qual);
//     h_nsh h_plane h_panel h_face h_layer h_straw (int, from StrawId); h_flag (uint: StrawHitFlag bits);
//     h_tc (int: index of the cluster of timeClusterTag that contains the hit, -1 none);
//     h_apr h_cpr (uint: bit i set if APR / CPR helix i contains the hit, i < 32);
//     h_mcp (int: index into the particle block of the particle that made the majority of the hit's straw hits,
//       -1 none); h_mcfrac (float: its fraction);
//     h_mct (float: true time of the hit's earliest StrawGasStep of that particle); h_mcpx h_mcpy h_mcpz (float: its
//       true momentum).
//   Time clusters (tc_*): tc_t0 tc_t0err (float), tc_nch tc_nsh (int), tc_hascalo (int), tc_caloE tc_calot (float),
//     tc_x tc_y tc_z (float: cluster position, TimeCluster::_pos).
//   Particles (mc_*; every SimParticle that is the majority particle of at least one combo hit):
//     mc_key (int: SimParticle key), mc_pdg, mc_proc (creation code), mc_primary (int 0/1: made by an event
//       generator), mc_parentpdg (0 if none);
//     mc_ox mc_oy mc_oz mc_ot (float: start position and time), mc_target (int: 1 if it starts inside the
//       stopping-target foils, within 3 mm);
//     mc_nsd (int: StrawDigiMCs), mc_nch (int: majority combo hits), mc_ntc (int: of those, in the TC holding most
//       of them), mc_tc (int: that TC, -1 none);
//     truth at the earliest StrawGasStep: mc_p mc_pt mc_pz mc_t0 mc_x0 mc_y0 mc_z0 (float), mc_q (int), helix
//       mc_R mc_xc mc_yc mc_lambda mc_d0 mc_phi0 (float; lambda = pz/(cB), sign as AprHelixTruthAna);
//     mc_lamr (float: lambda in the RobustHelix convention, dz/dphi signed by the rotation sense, comparable to
//       ah_lambda); mc_plast (float: momentum at the latest StrawGasStep).
//   Helices: ah_* (aprHelixTag), ch_* (cprHelixTag) and, if gnnHelixTag is set, mh_* (gnnHelixTag):
//     _R _xc _yc _lambda _fz0 _t0 _chi2xy _chi2zphi (float), _nch _nsh (int), _tc (int: the TZ cluster holding more than
//     50% of the helix's combo hits, -1 none), _mcp (int: majority particle index, -1), _nshmc (int: straw hits
//     of it). With gnnHelixTag also: h_ml (uint: hit bit mask as h_apr), nml (int), hasMl (bool).
///////////////////////////////////////////////////////////////////////////////

#include "art/Framework/Core/EDAnalyzer.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Principal/Run.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art_root_io/TFileService.h"
#include "canvas/Persistency/Common/TriggerResults.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/OptionalAtom.h"
#include "fhiclcpp/types/Sequence.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

#include "Offline/BFieldGeom/inc/BFieldManager.hh"
#include "Offline/GeometryService/inc/DetectorSystem.hh"
#include "Offline/GeometryService/inc/GeomHandle.hh"
#include "Offline/MCDataProducts/inc/SimParticle.hh"
#include "Offline/MCDataProducts/inc/StrawDigiMC.hh"
#include "Offline/MCDataProducts/inc/StrawGasStep.hh"
#include "Offline/Mu2eUtilities/inc/TriggerResultsNavigator.hh"
#include "Offline/RecoDataProducts/inc/CaloCluster.hh"
#include "Offline/RecoDataProducts/inc/ComboHit.hh"
#include "Offline/RecoDataProducts/inc/HelixSeed.hh"
#include "Offline/RecoDataProducts/inc/TimeCluster.hh"
#include "Offline/StoppingTargetGeom/inc/StoppingTarget.hh"

#include "CLHEP/Units/PhysicalConstants.h"
#include "TTree.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace mu2e {

  class GNNHelixDump : public art::EDAnalyzer {
  public:
    struct Config {
      using Name = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<art::InputTag> chTag {Name("comboHitTag"), Comment("combo hits (TrigFlagPH)")};
      fhicl::Atom<art::InputTag> tcTag {Name("timeClusterTag"), Comment("TZ time clusters (main instance)")};
      fhicl::Atom<art::InputTag> aprTag {Name("aprHelixTag"), Comment("APR merged helices")};
      fhicl::Atom<art::InputTag> cprTag {Name("cprHelixTag"), Comment("CPR merged helices")};
      fhicl::OptionalAtom<art::InputTag> mlTag {Name("gnnHelixTag"), Comment("optional extra helix collection (GNNHelixFinder); absent: no mh_* branches")};
      fhicl::Atom<art::InputTag> sdmcTag {Name("strawDigiMCTag"), Comment("StrawDigiMC collection")};
      fhicl::Sequence<std::string> paths {Name("triggerPaths"), Comment("trigger paths of this process to record (trig_<path>)"), std::vector<std::string>{}};
      fhicl::Atom<bool> onlyTCHits {Name("onlyTCHits"), Comment("dump only the hits that are in a time cluster"), false};
    };
    using Parameters = art::EDAnalyzer::Table<Config>;
    explicit GNNHelixDump(const Parameters& config);
    void beginJob() override;
    void beginRun(const art::Run&) override;
    void analyze(const art::Event& event) override;
    void endJob() override;

  private:
    using SHIV = std::vector<StrawHitIndex>;
    // truth of one SimParticle, built from the StrawDigiMCs
    struct PInfo {
      int nsd = 0;
      double tfirst = 1.e30, tlast = -1.e30;
      CLHEP::Hep3Vector posFirst, momFirst, momLast;
      int nch = 0;
      std::map<int, int> perTC; // TC -> N(combo hits)
    };
    static int charge(int pdg);
    // made by an event generator: SimParticle::isPrimary() only knows creationCode mu2ePrimary, and the
    // generator Ptr is null in mixed dig files; the stopped-muon generators set their own creation codes
    static bool isGenerated(const SimParticle& sp) {
      if (sp.fromGenerator()) return true;
      switch (sp.creationCode().id()) {
        case ProcessCode::mu2ePrimary: case ProcessCode::mu2eCeMinusEndpoint: case ProcessCode::mu2eCeMinusLeadingLog:
        case ProcessCode::mu2eCePlusEndpoint: case ProcessCode::mu2eCePlusLeadingLog: case ProcessCode::mu2eDIOLeadingLog:
        case ProcessCode::mu2eInternalRMC: case ProcessCode::mu2eExternalRMC: case ProcessCode::mu2eFlateMinus:
        case ProcessCode::mu2eFlatePlus: case ProcessCode::mu2eFlatPhoton: case ProcessCode::mu2eFlatMuMinus:
        case ProcessCode::mu2eFlatMuPlus: case ProcessCode::mu2eMuonBNV: return true;
        default: return false;
      }
    }
    bool inTarget(const CLHEP::Hep3Vector& posDet) const;
    void clearAll();
    void fillHelices(const HelixSeedCollection& col, const ComboHitCollection& chcol, const StrawDigiMCCollection* sdmcs,
                     const std::vector<int>& rowOfCH, const std::vector<std::vector<int>>& chOfSH,
                     const std::map<art::Ptr<SimParticle>, int>& pidx, int which, art::ProductID tcid);

    art::InputTag _chTag, _tcTag, _aprTag, _cprTag, _sdmcTag, _mlTag;
    bool _hasMLTag = false;
    std::vector<std::string> _paths;
    bool _onlyTC;
    std::vector<int> _pass;
    double _bzConv = 0.; // MeV/c per mm
    double _tgtTol = 3.; // mm
    TTree* _tree = nullptr;

    // job counters
    long _nHitsTot = 0, _nSidChecked = 0, _nSidMismatch = 0, _nHelHits = 0, _nHelHitsMatched = 0, _nHelHitsFallback = 0;

    // event
    int _run, _subrun, _event, _nhit, _ntc, _npart, _napr, _ncpr;
    bool _hasTC, _hasApr, _hasCpr;
    // hits
    std::vector<float> h_x, h_y, h_z, h_t, h_tcorr, h_edep, h_ures, h_vres, h_tres, h_wdist, h_ux, h_uy, h_qual, h_mcfrac, h_mct, h_mcpx, h_mcpy, h_mcpz;
    std::vector<int> h_nsh, h_plane, h_panel, h_face, h_layer, h_straw, h_tc, h_mcp;
    std::vector<unsigned> h_flag, h_apr, h_cpr;
    // time clusters
    std::vector<float> tc_t0, tc_t0err, tc_caloE, tc_calot, tc_x, tc_y, tc_z;
    std::vector<int> tc_nch, tc_nsh, tc_hascalo;
    // particles
    std::vector<int> mc_key, mc_pdg, mc_proc, mc_primary, mc_parentpdg, mc_target, mc_nsd, mc_nch, mc_ntc, mc_tc, mc_q;
    std::vector<float> mc_ox, mc_oy, mc_oz, mc_ot, mc_p, mc_pt, mc_pz, mc_t0, mc_x0, mc_y0, mc_z0, mc_R, mc_xc, mc_yc, mc_lambda, mc_d0, mc_phi0, mc_lamr, mc_plast;
    // helices
    std::vector<float> ah_R, ah_xc, ah_yc, ah_lambda, ah_fz0, ah_t0, ah_chi2xy, ah_chi2zphi;
    std::vector<int> ah_nch, ah_nsh, ah_tc, ah_mcp, ah_nshmc;
    std::vector<float> ch_R, ch_xc, ch_yc, ch_lambda, ch_fz0, ch_t0, ch_chi2xy, ch_chi2zphi;
    std::vector<int> ch_nch, ch_nsh, ch_tc, ch_mcp, ch_nshmc;
    std::vector<float> mh_R, mh_xc, mh_yc, mh_lambda, mh_fz0, mh_t0, mh_chi2xy, mh_chi2zphi;
    std::vector<int> mh_nch, mh_nsh, mh_tc, mh_mcp, mh_nshmc;
    std::vector<unsigned> h_ml;
    int _nml = 0;
    bool _hasMl = false;
  };

  GNNHelixDump::GNNHelixDump(const Parameters& config) :
    art::EDAnalyzer{config}, _chTag(config().chTag()), _tcTag(config().tcTag()), _aprTag(config().aprTag()), _cprTag(config().cprTag()),
    _sdmcTag(config().sdmcTag()), _paths(config().paths()), _onlyTC(config().onlyTCHits()), _pass(_paths.size(), 0) {
    art::InputTag t;
    if (config().mlTag(t)) { _mlTag = t; _hasMLTag = true; }
  }

  void GNNHelixDump::beginJob() {
    art::ServiceHandle<art::TFileService> tfs;
    _tree = tfs->make<TTree>("events", "GNN helix dump");
    _tree->Branch("run", &_run); _tree->Branch("subrun", &_subrun); _tree->Branch("event", &_event);
    _tree->Branch("nhit", &_nhit); _tree->Branch("ntc", &_ntc); _tree->Branch("npart", &_npart);
    _tree->Branch("napr", &_napr); _tree->Branch("ncpr", &_ncpr);
    _tree->Branch("hasTC", &_hasTC); _tree->Branch("hasApr", &_hasApr); _tree->Branch("hasCpr", &_hasCpr);
    for (size_t i = 0; i < _paths.size(); ++i) _tree->Branch(("trig_" + _paths[i]).c_str(), &_pass[i]);
#define B(x) _tree->Branch(#x, &x)
    B(h_x); B(h_y); B(h_z); B(h_t); B(h_tcorr); B(h_edep); B(h_ures); B(h_vres); B(h_tres); B(h_wdist); B(h_ux); B(h_uy); B(h_qual);
    B(h_nsh); B(h_plane); B(h_panel); B(h_face); B(h_layer); B(h_straw); B(h_flag); B(h_tc); B(h_apr); B(h_cpr);
    B(h_mcp); B(h_mcfrac); B(h_mct); B(h_mcpx); B(h_mcpy); B(h_mcpz);
    B(tc_t0); B(tc_t0err); B(tc_nch); B(tc_nsh); B(tc_hascalo); B(tc_caloE); B(tc_calot); B(tc_x); B(tc_y); B(tc_z);
    B(mc_key); B(mc_pdg); B(mc_proc); B(mc_primary); B(mc_parentpdg); B(mc_ox); B(mc_oy); B(mc_oz); B(mc_ot); B(mc_target);
    B(mc_nsd); B(mc_nch); B(mc_ntc); B(mc_tc); B(mc_p); B(mc_pt); B(mc_pz); B(mc_t0); B(mc_x0); B(mc_y0); B(mc_z0); B(mc_q);
    B(mc_R); B(mc_xc); B(mc_yc); B(mc_lambda); B(mc_d0); B(mc_phi0); B(mc_lamr); B(mc_plast);
    B(ah_R); B(ah_xc); B(ah_yc); B(ah_lambda); B(ah_fz0); B(ah_t0); B(ah_chi2xy); B(ah_chi2zphi); B(ah_nch); B(ah_nsh); B(ah_tc); B(ah_mcp); B(ah_nshmc);
    if (_hasMLTag) {
      B(mh_R); B(mh_xc); B(mh_yc); B(mh_lambda); B(mh_fz0); B(mh_t0); B(mh_chi2xy); B(mh_chi2zphi); B(mh_nch); B(mh_nsh); B(mh_tc); B(mh_mcp); B(mh_nshmc);
      B(h_ml); _tree->Branch("nml", &_nml); _tree->Branch("hasMl", &_hasMl);
    }
    B(ch_R); B(ch_xc); B(ch_yc); B(ch_lambda); B(ch_fz0); B(ch_t0); B(ch_chi2xy); B(ch_chi2zphi); B(ch_nch); B(ch_nsh); B(ch_tc); B(ch_mcp); B(ch_nshmc);
#undef B
  }

  void GNNHelixDump::beginRun(const art::Run&) {
    GeomHandle<BFieldManager> bfmgr;
    GeomHandle<DetectorSystem> det;
    const double bz = bfmgr->getBField(det->toMu2e(CLHEP::Hep3Vector(0., 0., 0.))).z();
    _bzConv = bz * CLHEP::c_light / 1000.; // MeV/c per mm
    GeomHandle<StoppingTarget> tgt;
    mf::LogInfo log("GNNHelixDump");
    log << "Bz = " << bz << " T, bzConv = " << _bzConv << " MeV/c per mm; target foils (detector coordinates, tolerance "
        << _tgtTol << " mm):\n";
    for (int i = 0; i < tgt->nFoils(); ++i) {
      const auto& f = tgt->foil(i);
      const auto c = f.centerInDetectorSystem();
      log << "  foil " << i << " center (" << c.x() << ", " << c.y() << ", " << c.z() << ") rOut " << f.rOut()
          << " halfThickness " << f.halfThickness() << " normal (" << f.normal().x() << ", " << f.normal().y() << ", " << f.normal().z() << ")\n";
    }
  }

  bool GNNHelixDump::inTarget(const CLHEP::Hep3Vector& p) const {
    GeomHandle<StoppingTarget> tgt;
    for (int i = 0; i < tgt->nFoils(); ++i) {
      const auto& f = tgt->foil(i);
      const auto c = f.centerInDetectorSystem();
      const double dz = std::fabs(p.z() - c.z());
      const double dr = std::hypot(p.x() - c.x(), p.y() - c.y());
      if (dz <= f.halfThickness() + _tgtTol && dr <= f.rOut() + _tgtTol) return true;
    }
    return false;
  }

  int GNNHelixDump::charge(int pdg) {
    const int a = std::abs(pdg), s = pdg > 0 ? 1 : -1;
    if (a == 11 || a == 13 || a == 15) return -s;
    if (a == 211 || a == 321 || a == 2212) return s;
    if (a > 1000000000) return s * ((a / 10000) % 1000);
    return 0;
  }

  void GNNHelixDump::clearAll() {
    for (auto* v : {&h_x, &h_y, &h_z, &h_t, &h_tcorr, &h_edep, &h_ures, &h_vres, &h_tres, &h_wdist, &h_ux, &h_uy, &h_qual, &h_mcfrac, &h_mct, &h_mcpx, &h_mcpy, &h_mcpz,
                    &tc_t0, &tc_t0err, &tc_caloE, &tc_calot, &tc_x, &tc_y, &tc_z,
                    &mc_ox, &mc_oy, &mc_oz, &mc_ot, &mc_p, &mc_pt, &mc_pz, &mc_t0, &mc_x0, &mc_y0, &mc_z0, &mc_R, &mc_xc, &mc_yc, &mc_lambda, &mc_d0, &mc_phi0, &mc_lamr, &mc_plast,
                    &ah_R, &ah_xc, &ah_yc, &ah_lambda, &ah_fz0, &ah_t0, &ah_chi2xy, &ah_chi2zphi,
                    &ch_R, &ch_xc, &ch_yc, &ch_lambda, &ch_fz0, &ch_t0, &ch_chi2xy, &ch_chi2zphi,
                    &mh_R, &mh_xc, &mh_yc, &mh_lambda, &mh_fz0, &mh_t0, &mh_chi2xy, &mh_chi2zphi}) v->clear();
    for (auto* v : {&h_nsh, &h_plane, &h_panel, &h_face, &h_layer, &h_straw, &h_tc, &h_mcp, &tc_nch, &tc_nsh, &tc_hascalo,
                    &mc_key, &mc_pdg, &mc_proc, &mc_primary, &mc_parentpdg, &mc_target, &mc_nsd, &mc_nch, &mc_ntc, &mc_tc, &mc_q,
                    &ah_nch, &ah_nsh, &ah_tc, &ah_mcp, &ah_nshmc, &ch_nch, &ch_nsh, &ch_tc, &ch_mcp, &ch_nshmc, &mh_nch, &mh_nsh, &mh_tc, &mh_mcp, &mh_nshmc}) v->clear();
    for (auto* v : {&h_flag, &h_apr, &h_cpr, &h_ml}) v->clear();
  }

  void GNNHelixDump::fillHelices(const HelixSeedCollection& col, const ComboHitCollection& chcol, const StrawDigiMCCollection* sdmcs,
                                const std::vector<int>& rowOfCH, const std::vector<std::vector<int>>& chOfSH,
                                const std::map<art::Ptr<SimParticle>, int>& pidx, int which, art::ProductID tcid) {
#define SEL(n) (which == 0 ? ah_##n : which == 1 ? ch_##n : mh_##n)
    auto& R = SEL(R); auto& xc = SEL(xc); auto& yc = SEL(yc);
    auto& lam = SEL(lambda); auto& fz0 = SEL(fz0); auto& t0 = SEL(t0);
    auto& c2xy = SEL(chi2xy); auto& c2zp = SEL(chi2zphi);
    auto& nch = SEL(nch); auto& nsh = SEL(nsh); auto& tcv = SEL(tc);
    auto& mcp = SEL(mcp); auto& nshmc = SEL(nshmc);
#undef SEL
    auto& hbits = which == 0 ? h_apr : which == 1 ? h_cpr : h_ml;
    for (size_t ih = 0; ih < col.size(); ++ih) {
      const auto& hs = col[ih];
      const auto& h = hs.helix();
      R.push_back(h.radius()); xc.push_back(h.centerx()); yc.push_back(h.centery());
      lam.push_back(h.lambda()); fz0.push_back(h.fz0()); t0.push_back(hs.t0().t0());
      c2xy.push_back(h.chi2dXY()); c2zp.push_back(h.chi2dZPhi());
      // TZ cluster index: the TC holding the majority of the helix's dumped combo hits (the HelixSeed
      // timeCluster Ptr of the merged helices does not point into the TZ collection; CPR has its own TCs)
      std::map<int, int> tcvotes;
      (void)tcid;
      const auto& hits = hs.hits();
      nch.push_back(hits.size());
      int nshl = 0;
      std::map<art::Ptr<SimParticle>, int> votes;
      SHIV shids;
      for (size_t i = 0; i < hits.size(); ++i) {
        shids.clear();
        hits.fillStrawHitIndices(i, shids);
        nshl += shids.size();
        // map to the dumped combo hit: majority of the straw hits
        std::map<int, int> chv;
        for (auto sh : shids) {
          if (sh < chOfSH.size() && !chOfSH[sh].empty()) ++chv[chOfSH[sh][0]];
          if (sdmcs && sh < sdmcs->size()) {
            const auto& sgs = (*sdmcs)[sh].earlyStrawGasStep();
            if (sgs.isNonnull()) ++votes[sgs->simParticle()];
          }
        }
        int ich = -1, best = 0;
        for (auto& [c, n] : chv) if (n > best) { best = n; ich = c; }
        ++_nHelHits;
        if (ich >= 0) ++_nHelHitsMatched;
        else {
          // fall back to a position match
          for (size_t j = 0; j < chcol.size(); ++j) {
            if ((chcol[j].pos() - hits[i].pos()).Mag2() < 1.e-6) { ich = j; ++_nHelHitsFallback; break; }
          }
        }
        if (ich >= 0 && ich < (int)rowOfCH.size() && rowOfCH[ich] >= 0) {
          if (ih < 32) hbits[rowOfCH[ich]] |= (1u << ih);
          if (h_tc[rowOfCH[ich]] >= 0) ++tcvotes[h_tc[rowOfCH[ich]]];
        }
      }
      int tcidx = -1, tcbest = 0;
      for (auto& [k, n] : tcvotes) if (2 * n > (int)hits.size() && n > tcbest) { tcbest = n; tcidx = k; }
      tcv.push_back(tcidx);
      nsh.push_back(nshl);
      int bp = -1, bn = 0;
      for (auto& [p, n] : votes) {
        if (n > bn) {
          bn = n;
          auto it = pidx.find(p);
          bp = (it != pidx.end()) ? it->second : -1;
        }
      }
      mcp.push_back(bp); nshmc.push_back(bn);
    }
  }

  void GNNHelixDump::analyze(const art::Event& event) {
    clearAll();
    _run = event.run(); _subrun = event.subRun(); _event = event.event();
    // trigger paths of this process
    if (!_paths.empty()) {
      art::Handle<art::TriggerResults> trH;
      event.getByLabel(art::InputTag("TriggerResults", "", moduleDescription().processName()), trH);
      if (!trH.isValid()) {
        throw cet::exception("GNNHelixDump") << "no TriggerResults of process " << moduleDescription().processName()
                                             << " (needed for triggerPaths)\n";
      }
      TriggerResultsNavigator nav(trH.product());
      for (size_t i = 0; i < _paths.size(); ++i) {
        if (!nav.validPath(_paths[i])) throw cet::exception("GNNHelixDump") << "triggerPaths: no path " << _paths[i] << "\n";
        _pass[i] = nav.accepted(_paths[i]);
      }
    }
    static const TimeClusterCollection noTC;
    static const HelixSeedCollection noHel;
    const auto& chcol = *event.getValidHandle<ComboHitCollection>(_chTag);
    art::Handle<TimeClusterCollection> tcH;
    event.getByLabel(_tcTag, tcH);
    _hasTC = tcH.isValid();
    const auto& tcs = _hasTC ? *tcH : noTC;
    art::Handle<HelixSeedCollection> aprH, cprH;
    event.getByLabel(_aprTag, aprH);
    event.getByLabel(_cprTag, cprH);
    _hasApr = aprH.isValid(); _hasCpr = cprH.isValid();
    const auto& aprcol = _hasApr ? *aprH : noHel;
    const auto& cprcol = _hasCpr ? *cprH : noHel;
    const StrawDigiMCCollection* sdmcs = event.getValidHandle<StrawDigiMCCollection>(_sdmcTag).product();

    _nhit = chcol.size(); _ntc = tcs.size(); _napr = aprcol.size(); _ncpr = cprcol.size();

    // TC of each combo hit
    std::vector<int> tcOf(chcol.size(), -1);
    for (size_t itc = 0; itc < tcs.size(); ++itc)
      for (auto idx : tcs[itc].hits())
        if (idx < tcOf.size() && tcOf[idx] < 0) tcOf[idx] = itc;

    // hits and their majority particle
    std::vector<int> rowOfCH(chcol.size(), -1);
    std::vector<std::vector<int>> chOfSH; // straw hit index -> combo hit
    std::map<art::Ptr<SimParticle>, int> pidx;
    std::vector<art::Ptr<SimParticle>> plist;
    std::vector<int> hitPart; // per row: particle index
    SHIV shids;
    for (size_t ich = 0; ich < chcol.size(); ++ich) {
      if (_onlyTC && tcOf[ich] < 0) continue;
      const auto& hit = chcol[ich];
      const int row = h_x.size();
      rowOfCH[ich] = row;
      h_x.push_back(hit.pos().x()); h_y.push_back(hit.pos().y()); h_z.push_back(hit.pos().z());
      h_t.push_back(hit.time()); h_tcorr.push_back(hit.correctedTime());
      h_edep.push_back(hit.energyDep()); h_ures.push_back(hit.wireRes()); h_vres.push_back(hit.transRes());
      h_tres.push_back(hit.timeRes()); h_wdist.push_back(hit.wireDist());
      h_ux.push_back(hit.uDir2D().x()); h_uy.push_back(hit.uDir2D().y()); h_qual.push_back(hit.qual());
      h_nsh.push_back(hit.nStrawHits());
      const auto& sid = hit.strawId();
      h_plane.push_back(sid.plane()); h_panel.push_back(sid.panel()); h_face.push_back(sid.face());
      h_layer.push_back(sid.layer()); h_straw.push_back(sid.straw());
      h_flag.push_back(static_cast<unsigned>(std::stoul(hit.flag().hex(), nullptr, 16)));
      h_apr.push_back(0u); h_cpr.push_back(0u); if (_hasMLTag) h_ml.push_back(0u);
      h_tc.push_back(tcOf[ich]);
      // truth
      int mp = -1; float mfrac = 0., mt = 0., mpx = 0., mpy = 0., mpz = 0.;
      shids.clear();
      const ComboHitCollection* base = chcol.fillStrawHitIndices(ich, shids);
      for (auto sh : shids) {
        if (chOfSH.size() <= sh) chOfSH.resize(sh + 1);
        chOfSH[sh].push_back(ich);
      }
      if (sdmcs) {
        std::map<art::Ptr<SimParticle>, int> votes;
        for (auto sh : shids) {
          ++_nSidChecked;
          if (sh >= sdmcs->size() || !base || sh >= base->size() || (*sdmcs)[sh].strawId() != (*base)[sh].strawId()) { ++_nSidMismatch; continue; }
          const auto& sgs = (*sdmcs)[sh].earlyStrawGasStep();
          if (sgs.isNonnull()) ++votes[sgs->simParticle()];
        }
        art::Ptr<SimParticle> best; int bn = 0;
        for (auto& [p, n] : votes) if (n > bn) { bn = n; best = p; }
        if (bn > 0) {
          auto it = pidx.find(best);
          if (it == pidx.end()) { it = pidx.emplace(best, plist.size()).first; plist.push_back(best); }
          mp = it->second;
          mfrac = float(bn) / std::max<size_t>(1, shids.size());
          double tmin = 1.e30;
          for (auto sh : shids) {
            if (sh >= sdmcs->size()) continue;
            const auto& sgs = (*sdmcs)[sh].earlyStrawGasStep();
            if (sgs.isNonnull() && sgs->simParticle() == best && sgs->time() < tmin) {
              tmin = sgs->time(); mt = tmin;
              mpx = sgs->momvec().x(); mpy = sgs->momvec().y(); mpz = sgs->momvec().z();
            }
          }
        }
      }
      h_mcp.push_back(mp); h_mcfrac.push_back(mfrac); h_mct.push_back(mt);
      h_mcpx.push_back(mpx); h_mcpy.push_back(mpy); h_mcpz.push_back(mpz);
      hitPart.push_back(mp);
    }
    _nHitsTot += chcol.size();

    // time clusters
    for (const auto& tc : tcs) {
      tc_t0.push_back(tc.t0().t0()); tc_t0err.push_back(tc.t0().t0Err());
      tc_nch.push_back(tc.nhits());
      int nsh = 0;
      for (auto idx : tc.hits()) if (idx < chcol.size()) nsh += chcol[idx].nStrawHits();
      tc_nsh.push_back(nsh);
      tc_hascalo.push_back(tc.hasCaloCluster() ? 1 : 0);
      tc_caloE.push_back(tc.hasCaloCluster() ? tc.caloCluster()->energyDep() : 0.f);
      tc_calot.push_back(tc.hasCaloCluster() ? tc.caloCluster()->time() : 0.f);
      tc_x.push_back(tc.position().x()); tc_y.push_back(tc.position().y()); tc_z.push_back(tc.position().z());
    }

    // particles
    _npart = plist.size();
    std::vector<PInfo> info(plist.size());
    for (size_t row = 0; row < hitPart.size(); ++row) {
      if (hitPart[row] < 0) continue;
      auto& pi = info[hitPart[row]];
      ++pi.nch;
      if (h_tc[row] >= 0) ++pi.perTC[h_tc[row]];
    }
    if (sdmcs && !plist.empty()) {
      for (const auto& mc : *sdmcs) {
        const auto& sgs = mc.earlyStrawGasStep();
        if (sgs.isNull()) continue;
        auto it = pidx.find(sgs->simParticle());
        if (it == pidx.end()) continue;
        auto& pi = info[it->second];
        ++pi.nsd;
        if (sgs->time() < pi.tfirst) { pi.tfirst = sgs->time(); pi.posFirst = sgs->position(); pi.momFirst = sgs->momvec(); }
        if (sgs->time() > pi.tlast) { pi.tlast = sgs->time(); pi.momLast = sgs->momvec(); }
      }
    }
    GeomHandle<DetectorSystem> det;
    for (size_t ip = 0; ip < plist.size(); ++ip) {
      const auto& sp = *plist[ip];
      const auto& pi = info[ip];
      mc_key.push_back(sp.id().asInt()); mc_pdg.push_back(sp.pdgId()); mc_proc.push_back(sp.creationCode().id());
      mc_primary.push_back(isGenerated(sp) ? 1 : 0);
      mc_parentpdg.push_back(sp.parent().isNonnull() ? int(sp.parent()->pdgId()) : 0);
      const auto o = det->toDetector(sp.startPosition());
      mc_ox.push_back(o.x()); mc_oy.push_back(o.y()); mc_oz.push_back(o.z()); mc_ot.push_back(sp.startGlobalTime());
      mc_target.push_back(inTarget(o) ? 1 : 0);
      mc_nsd.push_back(pi.nsd); mc_nch.push_back(pi.nch);
      int btc = -1, bn = 0;
      for (auto& [t, n] : pi.perTC) if (n > bn) { bn = n; btc = t; }
      mc_ntc.push_back(bn); mc_tc.push_back(btc);
      const int q = charge(sp.pdgId());
      mc_q.push_back(q);
      if (pi.nsd > 0) {
        const auto& m = pi.momFirst; const auto& x = pi.posFirst;
        const double pt = m.perp(), pz = m.z();
        mc_p.push_back(m.mag()); mc_pt.push_back(pt); mc_pz.push_back(pz); mc_t0.push_back(pi.tfirst);
        mc_x0.push_back(x.x()); mc_y0.push_back(x.y()); mc_z0.push_back(x.z());
        mc_plast.push_back(pi.momLast.mag());
        // helix: R = pT/|bzConv| > 0 (RobustHelix radius is positive), lambda = pz/|bzConv| (as AprHelixTruthAna),
        // lamr = dz/dphi, the RobustHelix lambda (the rotation sense is in its sign), phi0 = azimuth at z = 0
        // (RobustHelix fz0: phi(z) = fz0 + z/lamr)
        const double rabs = pt / std::fabs(_bzConv);
        const double lam = pz / std::fabs(_bzConv);
        const double s = q * (_bzConv > 0 ? 1. : -1.); // as AprHelixTruthAna: center = pos + R s (py, -px)/pt
        const double xc = pt > 0 ? x.x() + rabs * s * m.y() / pt : x.x();
        const double yc = pt > 0 ? x.y() - rabs * s * m.x() / pt : x.y();
        mc_R.push_back(rabs); mc_xc.push_back(xc); mc_yc.push_back(yc); mc_lambda.push_back(lam);
        mc_d0.push_back(std::hypot(xc, yc) - rabs);
        const double sense = ((x.x() - xc) * m.y() - (x.y() - yc) * m.x()) >= 0. ? 1. : -1.; // counterclockwise
        const double lamr = sense * lam;
        mc_lamr.push_back(lamr);
        double phi = std::atan2(x.y() - yc, x.x() - xc);
        if (lamr != 0.) phi -= x.z() / lamr;
        phi = std::remainder(phi, 2. * M_PI);
        mc_phi0.push_back(phi);
      } else {
        for (auto* v : {&mc_p, &mc_pt, &mc_pz, &mc_t0, &mc_x0, &mc_y0, &mc_z0, &mc_R, &mc_xc, &mc_yc, &mc_lambda, &mc_d0, &mc_phi0, &mc_lamr, &mc_plast}) v->push_back(0.f);
      }
    }

    // helices
    fillHelices(aprcol, chcol, sdmcs, rowOfCH, chOfSH, pidx, 0, tcH.isValid() ? tcH.id() : art::ProductID());
    fillHelices(cprcol, chcol, sdmcs, rowOfCH, chOfSH, pidx, 1, tcH.isValid() ? tcH.id() : art::ProductID());
    if (_hasMLTag) {
      art::Handle<HelixSeedCollection> mlH;
      event.getByLabel(_mlTag, mlH);
      _hasMl = mlH.isValid();
      const auto& mlcol = _hasMl ? *mlH : noHel;
      _nml = mlcol.size();
      fillHelices(mlcol, chcol, sdmcs, rowOfCH, chOfSH, pidx, 2, tcH.isValid() ? tcH.id() : art::ProductID());
    }
    _tree->Fill();
  }

  void GNNHelixDump::endJob() {
    mf::LogInfo("GNNHelixDump") << "straw-hit index -> StrawDigiMC alignment: " << _nSidChecked << " straw hits checked, " << _nSidMismatch
                               << " strawId mismatches; helix hits: " << _nHelHits << ", matched by straw hits " << _nHelHitsMatched
                               << ", by position " << _nHelHitsFallback;
  }

} // namespace mu2e

DEFINE_ART_MODULE(mu2e::GNNHelixDump)
