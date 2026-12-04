/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "cgemm_helper.h"

#include "common/util/system.h"
#include "nccl.h"

namespace transformer_engine {
namespace jax {

ncclUniqueId CommunicatorHandler::coordinate_nccl_unique_id(const std::string &id_type) {
  ncclUniqueId unique_id;

  int tp_domain_id = get_tp_domain_id();
  bool is_tp_leader = (get_local_device_id_within_tp_domain() == 0);

  std::string base_path = getenv<std::string>("NVTE_JAX_NCCL_FILE_PATH", "/tmp");
  std::string id_file = base_path + "/nccl_" + id_type + "_unique_id_" +
                        std::to_string(num_total_devices) + "_" + std::to_string(tp_size) +
                        "_domain_" + std::to_string(tp_domain_id) + ".bin";

  if (is_tp_leader) {
    NVTE_CHECK_NCCL(ncclGetUniqueId(&unique_id));

    // Write the ID to a temporary file
    std::ofstream file(id_file, std::ios::binary);
    NVTE_CHECK(file.is_open(), "Failed to create NCCL unique ID file: ", id_file);
    file.write(reinterpret_cast<const char *>(&unique_id), sizeof(ncclUniqueId));
    file.close();
  } else {
    // Wait for the ID file to be created and read it
    int attempts = 0;
    const int max_attempts = 100;
    while (attempts < max_attempts) {
      std::ifstream file(id_file, std::ios::binary);
      if (file.is_open()) {
        file.read(reinterpret_cast<char *>(&unique_id), sizeof(ncclUniqueId));
        if (file.gcount() == sizeof(ncclUniqueId)) {
          file.close();
          break;
        }
        file.close();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      attempts++;
    }
    NVTE_CHECK(attempts < max_attempts,
               "Timeout waiting for " + id_type + " NCCL unique ID file from leader: ", id_file);
  }

  if (is_tp_leader) {
    _nccl_id_file_name.push_back(id_file);
  }

  return unique_id;
}

void CommunicatorHandler::init(int num_total_devices, int num_devices_per_process, int process_id,
                               int tp_size) {
  // Validate inputs
  NVTE_CHECK(num_devices_per_process == 1,
             "num_devices_per_process must be == 1, got num_devices_per_process=",
             num_devices_per_process);
  NVTE_CHECK(num_total_devices >= 1,
             "num_total_devices must be >= 1, got num_total_devices=", num_total_devices);
  NVTE_CHECK(
      num_total_devices % num_devices_per_process == 0,
      "num_total_devices must be divisible by num_devices_per_process, got num_total_devices=",
      num_total_devices, ", num_devices_per_process=", num_devices_per_process);

  // Validate TP size
  NVTE_CHECK(tp_size > 0, "tp_size must be > 0, got tp_size=", tp_size);
  NVTE_CHECK(num_total_devices % tp_size == 0,
             "num_total_devices must be divisible by tp_size, got num_total_devices=",
             num_total_devices, ", tp_size=", tp_size);

  auto &handler = get(false);
  handler.num_total_devices = num_total_devices;
  handler.num_devices_per_process = num_devices_per_process;
  handler.process_id = process_id;
  handler.num_processes = num_total_devices / num_devices_per_process;
  handler.tp_size = tp_size;
  handler.tp_num_domains = num_total_devices / tp_size;

  // Initialize vectors with the correct size
  handler.local_device_ids_within_process.resize(num_devices_per_process);
  handler.local_device_ids_within_tp_domain.resize(num_devices_per_process);
  handler.tp_domain_ids.resize(num_devices_per_process);
  handler.global_device_ids.resize(num_devices_per_process);
  handler.tp_comms.resize(num_devices_per_process);

  NVTE_CHECK(0 <= process_id && process_id < handler.num_processes,
             "Invalid process_id=", process_id, ", which is out of range [0, ",
             handler.num_processes, ")");

  // Initialize local devices and calculate their global device IDs and TP topology
  for (int local_idx = 0; local_idx < num_devices_per_process; local_idx++) {
    // Use the device that JAX has already assigned to this process
    int current_device;
    NVTE_CHECK_CUDA(cudaGetDevice(&current_device));
    handler.local_device_ids_within_process[local_idx] = current_device;
    handler.global_device_ids[local_idx] = process_id * num_devices_per_process + local_idx;

    // Calculate TP-related values for this device
    int global_device_id = handler.global_device_ids[local_idx];
    if (num_devices_per_process == tp_size) {
      // Scenario 1: Multi-device per process - TP domain = single process
      handler.local_device_ids_within_tp_domain[local_idx] = local_idx;
      handler.tp_domain_ids[local_idx] = process_id;
    } else {
      // Scenario 2: Single device per process - TP domain spans multiple processes
      handler.local_device_ids_within_tp_domain[local_idx] = global_device_id % tp_size;
      handler.tp_domain_ids[local_idx] = global_device_id / tp_size;
    }
  }

  ncclUniqueId tp_id = handler.coordinate_nccl_unique_id("tp");

  NVTE_CHECK_NCCL(ncclGroupStart());
  for (int local_idx = 0; local_idx < num_devices_per_process; local_idx++) {
    NVTE_CHECK_CUDA(cudaSetDevice(handler.local_device_ids_within_process[local_idx]));
    int tp_local_rank = handler.local_device_ids_within_tp_domain[local_idx];
    NVTE_CHECK_NCCL(
        ncclCommInitRank(&handler.tp_comms[local_idx], handler.tp_size, tp_id, tp_local_rank));
  }
  NVTE_CHECK_NCCL(ncclGroupEnd());

  // Allocate device memory for barrier operations
  NVTE_CHECK_CUDA(cudaMalloc(&handler._device_barrier, sizeof(int)));

  handler._initialize = true;
}

void InitializeCgemmCommunicator(int num_total_devices, int num_devices_per_process, int process_id,
                                 int tp_size, int num_max_streams, int gemm_priority,
                                 int comm_priority, int num_comm_sm, bool use_ce, bool aggregate_ag,
                                 bool use_cublasmp) {
  auto &config = CgemmConfig::get(false);
  config.init(num_max_streams, gemm_priority, comm_priority, num_comm_sm, use_ce, aggregate_ag,
              use_cublasmp);
  auto &handler = CommunicatorHandler::get(false);
  handler.init(num_total_devices, num_devices_per_process, process_id, tp_size);
}

namespace {

template <typename T>
void set_comm_gemm_attribute(NVTECommGemmCtx *ctx, NVTECommGemmAttribute attr, T value) {
  nvte_comm_gemm_ctx_set_attribute(ctx, attr, &value, sizeof(value));
}

}  // namespace

NVTECommGemmCtx *CollectiveGemmPlanRegistry::get_context(std::vector<size_t> buffer_shape,
                                                         DType dtype,
                                                         JAXX_Collective_Op collective_op,
                                                         cudaStream_t stream) {
  auto &comm_handler = CommunicatorHandler::get();
  auto &cgemm_config = CgemmConfig::get();

  int device_idx = comm_handler.get_local_device_idx_for_current_device();
  int64_t plan_id = 0;
  hash_combine(plan_id, buffer_shape[0], buffer_shape[1], static_cast<size_t>(dtype),
               static_cast<int>(collective_op), comm_handler.tp_size, cgemm_config.num_max_streams,
               cgemm_config.gemm_priority, cgemm_config.comm_priority, cgemm_config.num_comm_sm,
               cgemm_config.use_ce, cgemm_config.aggregate_ag, device_idx,
               cgemm_config.use_cublasmp);

  std::lock_guard<std::mutex> lock(mutex);
  auto it = plan_map.find(plan_id);
  if (it != plan_map.end()) {
    return it->second;
  }

  // Creating a context sets up communication over the TP group, which a CUDA graph can't capture.
  cudaStreamCaptureStatus capture_status;
  NVTE_CHECK_CUDA(cudaStreamIsCapturing(stream, &capture_status));
  NVTE_CHECK(capture_status == cudaStreamCaptureStatusNone,
             "first use of a comm+GEMM context must happen outside CUDA graph capture; run an "
             "eager warmup iteration");

  if (comm_handler.num_devices_per_process == comm_handler.tp_size) {
    // Multi-device per process
  } else if (comm_handler.num_devices_per_process == 1) {
    // Single device per process
    NVTE_CHECK(comm_handler.num_total_devices % comm_handler.tp_size == 0,
               "For single device per process, num_total_devices must be divisible by tp_size, "
               "got num_total_devices=",
               comm_handler.num_total_devices, ", tp_size=", comm_handler.tp_size);
  } else {
    NVTE_ERROR("Unsupported TP configuration: num_devices_per_process=",
               comm_handler.num_devices_per_process, ", tp_size=", comm_handler.tp_size,
               ". Supported scenarios: "
               "(1) num_devices_per_process == tp_size (multi-device per process), "
               "(2) num_devices_per_process == 1 (single device per process)");
  }

  std::unique_ptr<NVTECommGemmCtx, decltype(&nvte_comm_gemm_ctx_destroy)> ctx(
      nvte_comm_gemm_ctx_create_v2(comm_handler.get_comm_for_current_device(), comm_handler.tp_size,
                                   comm_handler.get_local_device_id_within_tp_domain(),
                                   cgemm_config.use_cublasmp ? kNVTECommGemmBackendCublasMp
                                                             : kNVTECommGemmBackendUserbuffers),
      &nvte_comm_gemm_ctx_destroy);
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrNumMaxStreams,
                          static_cast<int32_t>(cgemm_config.num_max_streams));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrCgaSize, static_cast<int32_t>(1));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrGemmPriority,
                          static_cast<int32_t>(cgemm_config.gemm_priority));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrCommPriority,
                          static_cast<int32_t>(cgemm_config.comm_priority));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrSetSmMargin, static_cast<uint8_t>(true));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrUseCopyEngine,
                          static_cast<uint8_t>(cgemm_config.use_ce));
  set_comm_gemm_attribute(ctx.get(), kNVTECommGemmAttrAggregate,
                          static_cast<uint8_t>(cgemm_config.aggregate_ag));
  plan_map[plan_id] = ctx.get();
  return ctx.release();
}

bool CollectiveGemmPlanRegistry::mark_warmed_up(NVTECommGemmCtx *ctx, int64_t gemm_signature) {
  int64_t key = 0;
  hash_combine(key, ctx, gemm_signature);
  std::lock_guard<std::mutex> lock(mutex);
  return warmed_up_gemms.insert(key).second;
}

void CommunicatorHandler::nccl_device_barrier_impl() {
  NVTE_CHECK(_initialize, "CommunicatorHandler must be initialized before using barrier");

  int device_idx = get_local_device_idx_for_current_device();
  ncclComm_t tp_comm = tp_comms[device_idx];

  NVTE_CHECK_NCCL(
      ncclAllReduce(_device_barrier, _device_barrier, 1, ncclInt, ncclSum, tp_comm, nullptr));
  cudaDeviceSynchronize();
}

CommunicatorHandler::~CommunicatorHandler() {
  if (_initialize && !tp_comms.empty()) {
    for (auto &comm : tp_comms) {
      if (comm != nullptr) {
        ncclCommDestroy(comm);
      }
    }
  }
  if (_device_barrier) cudaFree(_device_barrier);

  for (const auto &file_path : _nccl_id_file_name) {
    std::remove(file_path.c_str());
  }
}

}  // namespace jax
}  // namespace transformer_engine
