///////////////////////////////////////////////////////////////////////////////
// TimeClusterMembershipDump: how many of the signal particle's straw hits land in the time clusters of
// each of several TimeClusterCollections (e.g. TrigTZClusterFinder, TrigCalTimePeakFinder).
//
// The signal particle is chosen as in AprHelixTruthAna: the highest-momentum e+- / mu+- with
// >= minHits straw hits (StrawDigiMCs). Per event (TTree "tcm"/"events") it records nsh (true straw hits),
// nsh_ch (of those, in the input combo hit collection), and per time-cluster collection i (in
// the order of timeClusterTags): N clusters, signal straw hits in the best cluster, in the union
// of all clusters, and the size / calo flag of the best cluster. The clusters index the combo hit
// collection comboHitTag (the straw-hit index is the StrawDigiMC index, see GNNHelixDump).
///////////////////////////////////////////////////////////////////////////////

#include "art/Framework/Core/EDAnalyzer.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art_root_io/TFileService.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/Sequence.h"

#include "Offline/MCDataProducts/inc/SimParticle.hh"
#include "Offline/MCDataProducts/inc/StrawDigiMC.hh"
#include "Offline/MCDataProducts/inc/StrawGasStep.hh"
#include "Offline/RecoDataProducts/inc/ComboHit.hh"
#include "Offline/RecoDataProducts/inc/TimeCluster.hh"
#include "Offline/DataProducts/inc/PDGCode.hh"

#include "TTree.h"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mu2e {

  class TimeClusterMembershipDump : public art::EDAnalyzer {
  public:
    struct Config {
      using Name = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<art::InputTag> chTag {Name("comboHitTag"), Comment("combo hits the time clusters index")};
      fhicl::Sequence<art::InputTag> tcTags {Name("timeClusterTags"), Comment("time cluster collections")};
      fhicl::Atom<art::InputTag> sdmcTag {Name("strawDigiMCTag"), Comment("StrawDigiMC collection")};
      fhicl::Atom<int> minHits {Name("minHits"), Comment("min straw hits of the signal particle"), 5};
    };
    using Parameters = art::EDAnalyzer::Table<Config>;
    explicit TimeClusterMembershipDump(const Parameters& config);
    void analyze(const art::Event& event) override;

  private:
    art::InputTag _chTag, _sdmcTag;
    std::vector<art::InputTag> _tcTags;
    int _minHits;
    TTree* _tree;
    int _run, _subrun, _event, _nsh, _nshch, _pdg;
    float _p;
    std::vector<int> _ncl, _best, _union, _bestsize, _bestcalo, _allsh, _bestidx;
  };

  TimeClusterMembershipDump::TimeClusterMembershipDump(const Parameters& config) :
    art::EDAnalyzer(config), _chTag(config().chTag()), _sdmcTag(config().sdmcTag()),
    _tcTags(config().tcTags()), _minHits(config().minHits()) {
    consumes<ComboHitCollection>(_chTag);
    consumes<StrawDigiMCCollection>(_sdmcTag);
    for (const auto& t : _tcTags) consumes<TimeClusterCollection>(t);
    art::ServiceHandle<art::TFileService> tfs;
    _tree = tfs->make<TTree>("events", "signal straw-hit membership in time clusters");
    _tree->Branch("run", &_run); _tree->Branch("subrun", &_subrun); _tree->Branch("event", &_event);
    _tree->Branch("pdg", &_pdg); _tree->Branch("p", &_p);
    _tree->Branch("nsh", &_nsh); _tree->Branch("nsh_ch", &_nshch);
    _tree->Branch("ncl", &_ncl); _tree->Branch("best", &_best); _tree->Branch("union", &_union);
    _tree->Branch("bestsize", &_bestsize); _tree->Branch("bestcalo", &_bestcalo);
    _tree->Branch("allsh", &_allsh); _tree->Branch("bestidx", &_bestidx);
  }

  void TimeClusterMembershipDump::analyze(const art::Event& event) {
    _run = event.run(); _subrun = event.subRun(); _event = event.event();
    const auto& sdmcs = *event.getValidHandle<StrawDigiMCCollection>(_sdmcTag);
    const auto& chcol = *event.getValidHandle<ComboHitCollection>(_chTag);

    // signal particle as in AprHelixTruthAna
    std::map<art::Ptr<SimParticle>, std::pair<int, std::pair<float, float>>> info;
    for (const auto& mc : sdmcs) {
      const auto& sgs = mc.earlyStrawGasStep();
      if (sgs.isNull()) continue;
      const auto& simp = sgs->simParticle();
      if (std::abs(simp->pdgId()) != PDGCode::e_minus && std::abs(simp->pdgId()) != PDGCode::mu_minus) continue;
      auto& in = info[simp];
      if (in.first == 0 || sgs->time() < in.second.first) in.second = {float(sgs->time()), float(sgs->momvec().mag())};
      ++in.first;
    }
    art::Ptr<SimParticle> sig;
    _nsh = 0; _pdg = 0; _p = 0.;
    float pbest = 0.;
    for (const auto& [simp, in] : info) {
      if (in.first < _minHits || in.second.second <= pbest) continue;
      pbest = in.second.second; sig = simp; _nsh = in.first; _p = pbest; _pdg = simp->pdgId();
    }
    // per combo hit: number of signal straw hits and total straw hits
    std::vector<int> csig(chcol.size(), 0), call(chcol.size(), 0);
    std::vector<StrawHitIndex> shids;
    _nshch = 0;
    for (size_t ich = 0; ich < chcol.size(); ++ich) {
      shids.clear();
      chcol.fillStrawHitIndices(ich, shids);
      call[ich] = shids.size();
      for (auto sh : shids) {
        const auto& sgs = sdmcs.at(sh).earlyStrawGasStep();
        if (sig.isNonnull() && sgs.isNonnull() && sgs->simParticle() == sig) ++csig[ich];
      }
      _nshch += csig[ich];
    }
    const size_t nt = _tcTags.size();
    _ncl.assign(nt, 0); _best.assign(nt, 0); _union.assign(nt, 0); _bestsize.assign(nt, 0);
    _bestcalo.assign(nt, 0); _allsh.assign(nt, 0); _bestidx.assign(nt, -1);
    for (size_t it = 0; it < nt; ++it) {
      art::Handle<TimeClusterCollection> h;
      event.getByLabel(_tcTags[it], h);
      if (!h.isValid()) continue;
      std::set<StrawHitIndex> uni, all;
      _ncl[it] = h->size();
      for (size_t ic = 0; ic < h->size(); ++ic) {
        const auto& tc = h->at(ic);
        int ns = 0, na = 0;
        for (auto m : tc.hits()) {
          if (m >= chcol.size()) continue;
          ns += csig[m]; na += call[m];
          uni.insert(m); all.insert(m);
        }
        if (ns > _best[it] || _bestidx[it] < 0) {
          _best[it] = ns; _bestsize[it] = na; _bestcalo[it] = tc.caloCluster().isNonnull() ? 1 : 0; _bestidx[it] = ic;
        }
      }
      int u = 0, a = 0;
      for (auto m : uni) u += csig[m];
      for (auto m : all) a += call[m];
      _union[it] = u; _allsh[it] = a;
    }
    _tree->Fill();
  }
} // namespace mu2e

DEFINE_ART_MODULE(mu2e::TimeClusterMembershipDump)
