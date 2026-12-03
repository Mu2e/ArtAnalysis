//Code generated automatically by TMVA for Inference of Model file [TrkOnlyPID_v1.onnx] at [Thu Dec  3 23:15:55 2026] 

#ifndef ROOT_TMVA_SOFIE_TRKONLYPID_V1
#define ROOT_TMVA_SOFIE_TRKONLYPID_V1

#include <algorithm>
#include <cmath>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_TrkOnlyPID_v1{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session {
// initialized tensors
std::vector<float> fTensor_sequential_1dense_1BiasAddReadVariableOp0 = std::vector<float>(5);
float * tensor_sequential_1dense_1BiasAddReadVariableOp0 = fTensor_sequential_1dense_1BiasAddReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_1CastReadVariableOp0 = std::vector<float>(20);
float * tensor_sequential_1dense_1CastReadVariableOp0 = fTensor_sequential_1dense_1CastReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_1_2CastReadVariableOp0 = std::vector<float>(50);
float * tensor_sequential_1dense_1_2CastReadVariableOp0 = fTensor_sequential_1dense_1_2CastReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_2_1BiasAddReadVariableOp0 = std::vector<float>(5);
float * tensor_sequential_1dense_2_1BiasAddReadVariableOp0 = fTensor_sequential_1dense_2_1BiasAddReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_1_2BiasAddReadVariableOp0 = std::vector<float>(10);
float * tensor_sequential_1dense_1_2BiasAddReadVariableOp0 = fTensor_sequential_1dense_1_2BiasAddReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_2_1CastReadVariableOp0 = std::vector<float>(50);
float * tensor_sequential_1dense_2_1CastReadVariableOp0 = fTensor_sequential_1dense_2_1CastReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_3_1AddReadVariableOp0 = std::vector<float>(1);
float * tensor_sequential_1dense_3_1AddReadVariableOp0 = fTensor_sequential_1dense_3_1AddReadVariableOp0.data();
std::vector<float> fTensor_sequential_1dense_3_1CastReadVariableOp0 = std::vector<float>(5);
float * tensor_sequential_1dense_3_1CastReadVariableOp0 = fTensor_sequential_1dense_3_1CastReadVariableOp0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(60);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor sequential_1dense_1Relu0 with size 20 bytes
float* tensor_sequential_1dense_1Relu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor sequential_1dense_1_2Relu0 with size 40 bytes
float* tensor_sequential_1dense_1_2Relu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 20);

 // Allocating memory for intermediate tensor sequential_1dense_2_1Relu0 with size 20 bytes
float* tensor_sequential_1dense_2_1Relu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor sequential_1dense_3_1MatMul_Gemm__60 with size 4 bytes
float* tensor_sequential_1dense_3_1MatMul_Gemm__60 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 56);

 // Allocating memory for intermediate tensor output with size 4 bytes
float* tensor_output = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 52);


Session(std::string filename ="TrkOnlyPID_v1.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_sequential_1dense_1BiasAddReadVariableOp0, "tensor_sequential_1dense_1BiasAddReadVariableOp0", 5);
   ReadTensorFromStream(f, tensor_sequential_1dense_1CastReadVariableOp0, "tensor_sequential_1dense_1CastReadVariableOp0", 20);
   ReadTensorFromStream(f, tensor_sequential_1dense_1_2CastReadVariableOp0, "tensor_sequential_1dense_1_2CastReadVariableOp0", 50);
   ReadTensorFromStream(f, tensor_sequential_1dense_2_1BiasAddReadVariableOp0, "tensor_sequential_1dense_2_1BiasAddReadVariableOp0", 5);
   ReadTensorFromStream(f, tensor_sequential_1dense_1_2BiasAddReadVariableOp0, "tensor_sequential_1dense_1_2BiasAddReadVariableOp0", 10);
   ReadTensorFromStream(f, tensor_sequential_1dense_2_1CastReadVariableOp0, "tensor_sequential_1dense_2_1CastReadVariableOp0", 50);
   ReadTensorFromStream(f, tensor_sequential_1dense_3_1AddReadVariableOp0, "tensor_sequential_1dense_3_1AddReadVariableOp0", 1);
   ReadTensorFromStream(f, tensor_sequential_1dense_3_1CastReadVariableOp0, "tensor_sequential_1dense_3_1CastReadVariableOp0", 5);
   f.close();

}

void doInfer(float const* tensor_input_layer,  std::vector<float> &output_tensor_output ){


//--------- Gemm
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_sequential_1dense_1Relu0, false, false, 5, 1, 4, 1,tensor_sequential_1dense_1CastReadVariableOp0, tensor_input_layer, 1,tensor_sequential_1dense_1BiasAddReadVariableOp0);
   for (int id = 0; id < 5 ; id++){
      tensor_sequential_1dense_1Relu0[id] = ((tensor_sequential_1dense_1Relu0[id] > 0 )? tensor_sequential_1dense_1Relu0[id] : 0);
   }

//--------- Gemm
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_sequential_1dense_1_2Relu0, false, false, 10, 1, 5, 1,tensor_sequential_1dense_1_2CastReadVariableOp0, tensor_sequential_1dense_1Relu0, 1,tensor_sequential_1dense_1_2BiasAddReadVariableOp0);
   for (int id = 0; id < 10 ; id++){
      tensor_sequential_1dense_1_2Relu0[id] = ((tensor_sequential_1dense_1_2Relu0[id] > 0 )? tensor_sequential_1dense_1_2Relu0[id] : 0);
   }

//--------- Gemm
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_sequential_1dense_2_1Relu0, false, false, 5, 1, 10, 1,tensor_sequential_1dense_2_1CastReadVariableOp0, tensor_sequential_1dense_1_2Relu0, 1,tensor_sequential_1dense_2_1BiasAddReadVariableOp0);
   for (int id = 0; id < 5 ; id++){
      tensor_sequential_1dense_2_1Relu0[id] = ((tensor_sequential_1dense_2_1Relu0[id] > 0 )? tensor_sequential_1dense_2_1Relu0[id] : 0);
   }

//--------- Gemm
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_sequential_1dense_3_1MatMul_Gemm__60, false, false, 1, 1, 5, 1,tensor_sequential_1dense_3_1CastReadVariableOp0, tensor_sequential_1dense_2_1Relu0, 1,tensor_sequential_1dense_3_1AddReadVariableOp0);

//------ Sigmoid -- 4
   for (int id = 0; id < 1 ; id++){
      tensor_output[id] = 1 / (1 + std::exp( - tensor_sequential_1dense_3_1MatMul_Gemm__60[id]));
   }
   using TMVA::Experimental::SOFIE::UTILITY::FillOutput;

   FillOutput(tensor_output, output_tensor_output, 1);
}



std::vector<float> infer(float const* tensor_input_layer){
   std::vector<float > output_tensor_output;
   doInfer(tensor_input_layer, output_tensor_output );
   return {output_tensor_output};
}
};   // end of Session

} //TMVA_SOFIE_TrkOnlyPID_v1

#endif  // ROOT_TMVA_SOFIE_TRKONLYPID_V1
