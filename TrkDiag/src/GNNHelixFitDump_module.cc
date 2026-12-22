///////////////////////////////////////////////////////////////////////////////
// GNNHelixFitDump: per-event ntuple (TTree "<label>/events") of the downstream stages of one trigger
// tracker path: merged helix seeds -> HelixFilter decision -> KinKal seed fit (KalSeed) -> KalSeedFilter
// decision, with MC truth of the fit hits. Run once per path (APR, GNN) next to GNNHelixDump, which stores
// the hits, particles and helix truth; the two trees are joined on (run, subrun, event) and the helix index.
//
// The filters of the path must run with noFilter : true, so that every stage runs for every event and the
// per-object decisions are read from their TriggerInfo (HelixFilter: helixes(), KalSeedFilter: tracks()).
// The KalSeed -> helix index comes from the KalHelixAssns of the fit module.
// Truth: TrkStrawHitSeed::index() indexes the StrawDigiMC; the majority SimParticle (SimParticle key, as
// mc_key of GNNHelixDump) of the active fit hits is stored with the number of active hits it made.
///////////////////////////////////////////////////////////////////////////////

#include "art/Framework/Core/EDAnalyzer.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art_root_io/TFileService.h"
#include "fhiclcpp/types/Atom.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

#include "Offline/MCDataProducts/inc/SimParticle.hh"
#include "Offline/MCDataProducts/inc/StrawDigiMC.hh"
#include "Offline/RecoDataProducts/inc/HelixSeed.hh"
#include "Offline/RecoDataProducts/inc/KalSeed.hh"
#include "Offline/RecoDataProducts/inc/KalSeedAssns.hh"
#include "Offline/RecoDataProducts/inc/TriggerInfo.hh"
#include "Offline/RecoDataProducts/inc/StrawHitFlag.hh"

#include "Offline/GeometryService/inc/GeomHandle.hh"
#include "Offline/ProditionsService/inc/ProditionsHandle.hh"
#include "Offline/TrackerConditions/inc/TrackerStatus.hh"
#include "Offline/TrackerGeom/inc/Tracker.hh"
#include "Offline/Mu2eUtilities/inc/HelixTool.hh"
#include "art/Framework/Principal/Run.h"
#include "TTree.h"

#include <cmath>
#include "CLHEP/Units/PhysicalConstants.h"
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mu2e {

  class GNNHelixFitDump : public art::EDAnalyzer {
  public:
    struct Config {
      using Name = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<art::InputTag> helixTag {Name("helixTag"), Comment("merged helix seeds that were fit")};
      fhicl::Atom<art::InputTag> ksTag {Name("kalSeedTag"), Comment("KalSeed collection (and its KalHelixAssns)")};
      fhicl::Atom<art::InputTag> hsInfoTag {Name("helixFilterTag"), Comment("HelixFilter (noFilter) TriggerInfo")};
      fhicl::Atom<art::InputTag> ksInfoTag {Name("kalSeedFilterTag"), Comment("KalSeedFilter (noFilter) TriggerInfo")};
      fhicl::Atom<art::InputTag> sdmcTag {Name("strawDigiMCTag"), Comment("StrawDigiMC collection")};
    };
    using Parameters = art::EDAnalyzer::Table<Config>;
    explicit GNNHelixFitDump(const Parameters& config);
    void beginRun(const art::Run&) override;
    void analyze(const art::Event& event) override;
    void endJob() override;

  private:
    art::InputTag _hTag, _ksTag, _hsInfo, _ksInfo, _sdmcTag;
    TTree* _tree = nullptr;
    const Tracker* _tracker = nullptr;
    ProditionsHandle<TrackerStatus> _trackerStatus_h;
    long _nHits = 0, _nSidBad = 0;
    int _run, _subrun, _event, _nhel, _nks;
    // per helix
    std::vector<int> hx_nch, hx_pass, hx_nfit;
    // HelixFilter cut variables per helix. Mirrors the variable computation in HelixFilter::checkHelix, which is a private
    // member of HelixFilter_module.cc (no shared header) and returns only pass/fail, so it cannot be called from here.
    std::vector<int> hv_ok, hv_nstraw, hv_nstraw_all, hv_nout, hv_hel, hv_ncalo;
    std::vector<float> hv_ratio, hv_chi2xy, hv_chi2zphi, hv_d0, hv_lam, hv_nloops, hv_mom, hv_pt, hv_edep, hv_mass, hv_slopesig, hv_t0, hv_R;
    // per KalSeed
    std::vector<int> ks_hel, ks_ok, ks_conv, ks_nhit, ks_nact, ks_ndof, ks_pass, ks_mckey, ks_nmc, ks_nstereo, ks_nplane, ks_q;
    std::vector<float> ks_chi2, ks_fitcon, ks_momerr, ks_p0, ks_pfirst, ks_pt0, ks_tdip, ks_d0, ks_t0;
  };

  GNNHelixFitDump::GNNHelixFitDump(const Parameters& c) :
    art::EDAnalyzer{c}, _hTag(c().helixTag()), _ksTag(c().ksTag()), _hsInfo(c().hsInfoTag()), _ksInfo(c().ksInfoTag()),
    _sdmcTag(c().sdmcTag()) {
    consumes<HelixSeedCollection>(_hTag);
    consumes<KalSeedCollection>(_ksTag);
    consumes<KalHelixAssns>(_ksTag);
    consumes<TriggerInfo>(_hsInfo);
    consumes<TriggerInfo>(_ksInfo);
    consumes<StrawDigiMCCollection>(_sdmcTag);
    art::ServiceHandle<art::TFileService> tfs;
    _tree = tfs->make<TTree>("events", "helix seeds, fits and filter decisions of one path");
#define I(n) _tree->Branch(#n, &n)
    _tree->Branch("run", &_run); _tree->Branch("subrun", &_subrun); _tree->Branch("event", &_event);
    I(_nhel); I(_nks);
    I(hx_nch); I(hx_pass); I(hx_nfit);
    I(hv_ok); I(hv_nstraw); I(hv_nstraw_all); I(hv_nout); I(hv_hel); I(hv_ncalo);
    I(hv_ratio); I(hv_chi2xy); I(hv_chi2zphi); I(hv_d0); I(hv_lam); I(hv_nloops); I(hv_mom); I(hv_pt); I(hv_edep); I(hv_mass); I(hv_slopesig); I(hv_t0); I(hv_R);
    I(ks_hel); I(ks_ok); I(ks_conv); I(ks_nhit); I(ks_nact); I(ks_ndof); I(ks_pass); I(ks_mckey); I(ks_nmc); I(ks_nstereo); I(ks_nplane); I(ks_q);
    I(ks_chi2); I(ks_fitcon); I(ks_momerr); I(ks_p0); I(ks_pfirst); I(ks_pt0); I(ks_tdip); I(ks_d0); I(ks_t0);
#undef I
  }

  void GNNHelixFitDump::beginRun(const art::Run&) {
    GeomHandle<Tracker> th;
    _tracker = th.get();
  }

  void GNNHelixFitDump::analyze(const art::Event& event) {
    for (auto* v : {&hx_nch, &hx_pass, &hx_nfit, &hv_ok, &hv_nstraw, &hv_nstraw_all, &hv_nout, &hv_hel, &hv_ncalo}) v->clear();
    for (auto* v : {&hv_ratio, &hv_chi2xy, &hv_chi2zphi, &hv_d0, &hv_lam, &hv_nloops, &hv_mom, &hv_pt, &hv_edep, &hv_mass, &hv_slopesig, &hv_t0, &hv_R}) v->clear();
    for (auto* v : {&ks_hel, &ks_ok, &ks_conv, &ks_nhit, &ks_nact, &ks_ndof, &ks_pass, &ks_mckey, &ks_nmc, &ks_nstereo, &ks_nplane, &ks_q}) v->clear();
    for (auto* v : {&ks_chi2, &ks_fitcon, &ks_momerr, &ks_p0, &ks_pfirst, &ks_pt0, &ks_tdip, &ks_d0, &ks_t0}) v->clear();
    _run = event.run(); _subrun = event.subRun(); _event = event.event();

    auto hH = event.getValidHandle<HelixSeedCollection>(_hTag);
    auto ksH = event.getValidHandle<KalSeedCollection>(_ksTag);
    auto asH = event.getValidHandle<KalHelixAssns>(_ksTag);
    auto hiH = event.getValidHandle<TriggerInfo>(_hsInfo);
    auto kiH = event.getValidHandle<TriggerInfo>(_ksInfo);
    const StrawDigiMCCollection* sdmcs = event.getValidHandle<StrawDigiMCCollection>(_sdmcTag).product();
    const auto& hcol = *hH; const auto& kcol = *ksH;
    _nhel = hcol.size(); _nks = kcol.size();

    hx_nch.assign(hcol.size(), 0); hx_pass.assign(hcol.size(), 0); hx_nfit.assign(hcol.size(), 0);
    for (size_t i = 0; i < hcol.size(); ++i) hx_nch[i] = hcol[i].hits().size();
    {
      const TrackerStatus& ts = _trackerStatus_h.get(event.id());
      HelixTool::StrawNoSignal noSignal = [&ts](StrawId const& sid) { return ts.noSignal(sid) || ts.suppress(sid); };
      for (const auto& hs : hcol) {
        HelixTool ht(&hs, _tracker, noSignal);
        const auto& hx = hs.helix();
        const float mm2MeV = 3. / 10.;
        int nall = 0, nout = 0;
        for (const auto& h : hs.hits()) { nall += h.nStrawHits(); if (h._flag.hasAnyProperty(StrawHitFlag::outlier)) ++nout; }
        hv_ok.push_back(hs.status().hasAllProperties(TrkFitFlag::helixOK));
        hv_nstraw.push_back(ht.nstrawhits()); hv_nstraw_all.push_back(nall); hv_nout.push_back(nout);
        hv_hel.push_back((int)hx.helicity().value()); hv_ncalo.push_back(hs.caloCluster().isNonnull());
        hv_ratio.push_back(ht.hitRatio()); hv_chi2xy.push_back(hx.chi2dXY()); hv_chi2zphi.push_back(hx.chi2dZPhi());
        hv_d0.push_back(hx.rcent() - hx.radius()); hv_lam.push_back(std::fabs(hx.lambda())); hv_nloops.push_back(ht.nLoops());
        hv_mom.push_back(hx.momentum() * mm2MeV); hv_pt.push_back(hx.radius() * mm2MeV); hv_edep.push_back(hs.hits().eDepAvg());
        const float slope = hs.recoDir().slope(), serr = std::fabs(hs.recoDir().slopeErr());
        const float pz = std::fabs(hx.lambda()) * mm2MeV, m2 = std::pow(pz * std::fabs(slope) * CLHEP::c_light, 2) - std::pow(hx.momentum() * mm2MeV, 2);
        hv_mass.push_back(m2 > 0.f ? std::sqrt(m2) : -1.f); hv_slopesig.push_back(serr > 0.f ? slope / serr : 0.f);
        hv_t0.push_back(hs.t0().t0()); hv_R.push_back(hx.radius());
      }
    }
    for (const auto& p : hiH->helixes()) if (p.id() == hH.id() && p.key() < hx_pass.size()) hx_pass[p.key()] = 1;
    std::vector<int> pass(kcol.size(), 0);
    for (const auto& p : kiH->tracks()) if (p.id() == ksH.id() && p.key() < pass.size()) pass[p.key()] = 1;
    std::vector<int> hel(kcol.size(), -1);
    for (const auto& a : *asH) {
      if (a.first.key() < hel.size()) hel[a.first.key()] = a.second.key();
    }

    for (size_t k = 0; k < kcol.size(); ++k) {
      const auto& ks = kcol[k];
      ks_hel.push_back(hel[k]);
      if (hel[k] >= 0 && hel[k] < (int)hx_nfit.size()) ++hx_nfit[hel[k]];
      ks_ok.push_back(ks.status().hasAllProperties(TrkFitFlag::kalmanOK));
      ks_conv.push_back(ks.status().hasAllProperties(TrkFitFlag::kalmanConverged));
      ks_nhit.push_back(ks.nHits(false)); ks_nact.push_back(ks.nHits(true));
      ks_ndof.push_back(ks.nDOF());
      ks_chi2.push_back(ks.nDOF() > 0 ? ks.chisquared() / ks.nDOF() : -1.f);
      ks_fitcon.push_back(ks.fitConsistency());
      ks_pass.push_back(pass[k]);
      // momentum at the t0 segment (as the filter) and at the segment of the earliest active hit
      double t0 = 0.;
      auto seg = ks.t0Segment(t0);
      ks_t0.push_back(t0);
      if (seg != ks.segments().end()) {
        auto m = seg->momentum3();
        ks_pt0.push_back(m.R()); ks_momerr.push_back(seg->momerr());
        ks_tdip.push_back(1.0 / std::tan(m.Theta()));
        ks_q.push_back(0);
        double d0 = 0.;
        auto pos = seg->position3();
        if (ks.loopHelixFit()) d0 = std::copysign(seg->loopHelix().minAxisDist(), pos.Cross(m).Z());
        ks_d0.push_back(d0);
      } else {
        ks_pt0.push_back(-1.f); ks_momerr.push_back(-1.f); ks_tdip.push_back(0.f); ks_q.push_back(0); ks_d0.push_back(0.f);
      }
      // truth and stereo/plane counts of the active hits
      std::map<int, int> votes;
      std::set<unsigned> st, pl;
      double tfirst = 1.e30;
      for (const auto& h : ks.hits()) {
        if (!h.flag().hasAllProperties(StrawHitFlag::active)) continue;
        st.insert(h._sid.stereoPanel()); pl.insert(h._sid.plane());
        if (h.particleToca() < tfirst) tfirst = h.particleToca();
        ++_nHits;
        if (sdmcs && h.index() < sdmcs->size()) {
          const auto& d = (*sdmcs)[h.index()];
          if (d.strawId() != h._sid) { ++_nSidBad; continue; }
          const auto& sgs = d.earlyStrawGasStep();
          if (sgs.isNonnull()) ++votes[sgs->simParticle()->id().asInt()];
        }
      }
      int bk = -1, bn = 0;
      for (auto& [key, n] : votes) if (n > bn) { bn = n; bk = key; }
      ks_mckey.push_back(bk); ks_nmc.push_back(bn);
      ks_nstereo.push_back(st.size()); ks_nplane.push_back(pl.size());
      if (tfirst < 1.e29 && !ks.segments().empty()) {
        auto s2 = ks.nearestSegment(tfirst);
        ks_pfirst.push_back(s2->momentum3().R());
      } else ks_pfirst.push_back(-1.f);
      ks_p0.push_back(ks_pt0.back());
    }
    _tree->Fill();
  }

  void GNNHelixFitDump::endJob() {
    mf::LogInfo("GNNHelixFitDump") << "active fit hits checked " << _nHits << ", strawId mismatches to StrawDigiMC " << _nSidBad;
  }

} // namespace mu2e

DEFINE_ART_MODULE(mu2e::GNNHelixFitDump)
