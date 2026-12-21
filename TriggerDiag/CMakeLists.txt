cet_build_plugin(TriggerMCMatch art::module
    REG_SOURCE src/TriggerMCMatch_module.cc
    LIBRARIES REG
      Offline::DataProducts
      Offline::MCDataProducts
      Offline::Mu2eUtilities
      Offline::RecoDataProducts
      art_root_io::TFileService_service
      ROOT::Tree
)

install_fhicl(SUBDIRS fcl SUBDIRNAME ArtAnalysis/TriggerDiag/fcl)
install_source(SUBDIRS src)
