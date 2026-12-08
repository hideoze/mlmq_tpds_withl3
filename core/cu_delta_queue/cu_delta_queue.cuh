#pragma once
#include "common.h"
#include <cub/cub.cuh>

#define DQ_READ_MIN 1

// Optional diagnostics only; disabled by default so timing builds incur zero extra atomics.
#ifndef DQ_CLAMP_DIAG
#define DQ_CLAMP_DIAG false
#endif
#if (DQ_CLAMP_DIAG == true)
__device__ extern unsigned long long g_dq_clamp;
#endif

#ifndef DQ_QUEUE_DIAG
#define DQ_QUEUE_DIAG false
#endif
#if (DQ_QUEUE_DIAG == true)
struct dq_queue_diag_metrics
{
    unsigned long long read_calls;
    unsigned long long read_success;
    unsigned long long read_empty;
    unsigned long long records;
    unsigned long long empty_no_work;
    unsigned long long empty_unpublished;
    unsigned long long empty_published;
    unsigned long long manager_calls;
    unsigned long long manager_pending;
};
__device__ extern dq_queue_diag_metrics g_dq_queue_diag;
#endif

// Multiple-Reader Multiple-Writer (MRMW) concurrent multi-bucket L2 delta queue
template <typename eletype>
struct l2_delta_queue
{
    static constexpr int DQ_MEM_BLOCK_SIZE = 512;

    eletype *data;

    // Number of finished write operations in each memory block
    int *block_write_done;

    // Per-bucket metadata (size: bucketNum)
    int *read_pos;
    int *read_ptr;
    int *bucket_read_done;
    int *write_reserve;
    int *last_read_warp;

    int *debug_write_done;

    // Total number of read elements completed
    int *read_done;

    // Active base bucket index
    int *first_pos;

    int *read_size;
    int *run_begin;

    // Total elements / blocks per bucket
    int total_size;
    int total_block_size;
    int shmem_offset;

    VALUE_TYPE delta;

    // Number of buckets, warp read batch size, max concurrently readable buckets
    int bucketNum;
    int batchSize;
    int bucket_max;

    init_status host_init(int max_size, mlmq_mdata &mdata, eletype init_limits, mlmq_setup setup)
    {
        bucketNum = setup.s_BNUM;
        batchSize = setup.s_l2_batch_size;
        bucket_max = setup.s_BUCKET_MAX;

        int all_total_size = max_size / (int)sizeof(eletype);
        int all_total_block_size = all_total_size / DQ_MEM_BLOCK_SIZE;
        cudaMalloc(&data, sizeof(eletype) * all_total_size);
        cudaMemset(data, 0, sizeof(eletype) * all_total_size);
        cudaMalloc(&block_write_done, sizeof(int) * all_total_block_size);
        cudaMemset(block_write_done, 0, sizeof(int) * all_total_block_size);

        // Round DOWN within the allocation so no bucket advertises unallocated tail blocks.
        total_size = all_total_size / bucketNum / DQ_MEM_BLOCK_SIZE * DQ_MEM_BLOCK_SIZE;
        total_block_size = total_size / DQ_MEM_BLOCK_SIZE;

        cudaMalloc(&read_pos, sizeof(int) * bucketNum);
        cudaMemset(read_pos, 0, sizeof(int) * bucketNum);
        cudaMalloc(&read_ptr, sizeof(int) * bucketNum);
        cudaMemset(read_ptr, 0, sizeof(int) * bucketNum);
        cudaMalloc(&bucket_read_done, sizeof(int) * bucketNum);
        cudaMemset(bucket_read_done, 0, sizeof(int) * bucketNum);
        cudaMalloc(&write_reserve, sizeof(int) * bucketNum);
        cudaMemset(write_reserve, 0, sizeof(int) * bucketNum);
        cudaMalloc(&last_read_warp, sizeof(int) * bucketNum);
        cudaMemset(last_read_warp, 0, sizeof(int) * bucketNum);

        cudaMalloc(&read_done, sizeof(int));
        cudaMemset(read_done, 0, sizeof(int));
        cudaMalloc(&first_pos, sizeof(int));
        cudaMemset(first_pos, 0, sizeof(int));
        cudaMalloc(&run_begin, sizeof(int));
        cudaMemset(run_begin, 0, sizeof(int));
        cudaMalloc(&debug_write_done, sizeof(int));
        cudaMemset(debug_write_done, 0, sizeof(int));

        int read_size_host = batchSize;
        cudaMalloc(&read_size, sizeof(int));
        cudaMemcpy(read_size, &read_size_host, sizeof(int), cudaMemcpyHostToDevice);

        shmem_offset = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK / (int)sizeof(int);
        delta = (setup.s_l2_delta > 0) ? setup.s_l2_delta : (VALUE_TYPE)1;

        return INIT_SUCCESS;
    }

    init_status host_reinit(int max_size, mlmq_mdata &mdata, eletype init_limits, mlmq_setup setup)
    {
        bucketNum = setup.s_BNUM;
        batchSize = setup.s_l2_batch_size;
        bucket_max = setup.s_BUCKET_MAX;

        int all_total_size = max_size / (int)sizeof(eletype);
        int all_total_block_size = all_total_size / DQ_MEM_BLOCK_SIZE;
        cudaMemset(data, 0, sizeof(eletype) * all_total_size);
        cudaMemset(block_write_done, 0, sizeof(int) * all_total_block_size);

        total_size = all_total_size / bucketNum / DQ_MEM_BLOCK_SIZE * DQ_MEM_BLOCK_SIZE;
        total_block_size = total_size / DQ_MEM_BLOCK_SIZE;

        cudaMemset(read_pos, 0, sizeof(int) * bucketNum);
        cudaMemset(read_ptr, 0, sizeof(int) * bucketNum);
        cudaMemset(bucket_read_done, 0, sizeof(int) * bucketNum);
        cudaMemset(write_reserve, 0, sizeof(int) * bucketNum);
        cudaMemset(last_read_warp, 0, sizeof(int) * bucketNum);

        cudaMemset(read_done, 0, sizeof(int));
        cudaMemset(first_pos, 0, sizeof(int));
        cudaMemset(run_begin, 0, sizeof(int));
        cudaMemset(debug_write_done, 0, sizeof(int));

        int read_size_host = batchSize;
        cudaMemcpy(read_size, &read_size_host, sizeof(int), cudaMemcpyHostToDevice);

        shmem_offset = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK / (int)sizeof(int);
        delta = (setup.s_l2_delta > 0) ? setup.s_l2_delta : (VALUE_TYPE)1;

        return INIT_SUCCESS;
    }

    __device__ init_status device_init(int bid, int wid, int lane_id)
    {
        extern __shared__ int s[];
        int *local_read_ptr = s + shmem_offset + 2 * bucketNum * wid;
        int *local_read_pos = s + shmem_offset + 2 * bucketNum * WARP_NUM_PER_BLOCK;

        for (int i = 0; i < bucketNum; i++)
            local_read_ptr[i] = -1;

        if (!wid)
        {
            for (int i = 0; i < bucketNum; i++)
                local_read_pos[i] = 0;
        }

        return INIT_SUCCESS;
    }

    __host__ __device__ int manage_warp_num()
    {
        return bucketNum;
    }

    __device__ __forceinline__ int get_bucket_addr(int bucket_addr, int dst_bucket_id)
    {
        return bucket_addr + dst_bucket_id * total_size;
    }

    __device__ __forceinline__ int get_block_addr(int block_addr, int dst_bucket_id)
    {
        return block_addr + dst_bucket_id * total_block_size;
    }

    __device__ read_status read(eletype *node_in, int &read_num, int bid, int wid, int lane_id, unsigned *debug_time)
    {
        extern __shared__ int s[];
        int *local_read_ptr = s + shmem_offset + 2 * bucketNum * wid;
        int *local_dst_read_ptr = local_read_ptr + bucketNum;
        int *local_read_pos = s + shmem_offset + 2 * bucketNum * WARP_NUM_PER_BLOCK;
        int current_read_size = batchSize;

#if (DQ_QUEUE_DIAG == true)
        int diag_queue_size = 0;
        int diag_available = 0;
        if (!lane_id)
        {
            diag_queue_size = get_queue_size();
            diag_available = get_available_queue_size();
        }
        diag_queue_size = __shfl_sync(FULL_MASK, diag_queue_size, 0);
        diag_available = __shfl_sync(FULL_MASK, diag_available, 0);
#endif

        read_num = 0;

        int first_pos_old = *((volatile int *)first_pos);
        int i = 0;
        while (i < bucket_max && read_num < DQ_READ_MIN)
        {
            int vec_id = (first_pos_old + i) % bucketNum;

            if (!lane_id && local_read_ptr[vec_id] == -1)
            {
                local_read_ptr[vec_id] = atomicAdd(&read_ptr[vec_id], current_read_size);
                local_dst_read_ptr[vec_id] = local_read_ptr[vec_id] + current_read_size;
            }

            __syncwarp();

            int old_read_pos = local_read_pos[vec_id];

            int bucket_read_num = 0;
            if (local_read_ptr[vec_id] < old_read_pos)
            {
                bucket_read_num = mlq_min(old_read_pos, local_dst_read_ptr[vec_id]) - local_read_ptr[vec_id];
                if (bucket_read_num > current_read_size) bucket_read_num = current_read_size;
            }

            if (bucket_read_num)
            {
                for (int cpy_iter = lane_id; cpy_iter < bucket_read_num; cpy_iter += WARP_SIZE)
                {
                    node_in[read_num + cpy_iter] = data[get_bucket_addr((local_read_ptr[vec_id] + cpy_iter) % total_size, vec_id)];
                }
                read_num += bucket_read_num;

                __syncwarp();

                if (!lane_id)
                {
                    local_read_ptr[vec_id] += bucket_read_num;
                    if (local_read_ptr[vec_id] == write_reserve[vec_id])
                        last_read_warp[vec_id] = bid * WARP_NUM_PER_BLOCK + wid;

                    atomicAdd(&bucket_read_done[vec_id], bucket_read_num);

                    if (local_read_ptr[vec_id] == local_dst_read_ptr[vec_id])
                    {
                        if (local_dst_read_ptr[vec_id] % DQ_MEM_BLOCK_SIZE == 0)
                            block_write_done[get_block_addr(((local_dst_read_ptr[vec_id] - 1) / DQ_MEM_BLOCK_SIZE) % total_block_size, vec_id)] = 0;
                        local_read_ptr[vec_id] = -1;
                    }
                }
            }
            else
            {
                i++;
            }
        }

        if (last_read_warp[first_pos_old % bucketNum] == bid * WARP_NUM_PER_BLOCK + wid && (i > 0 || read_num == 0))
        {
            int first_size = get_bucket_size(first_pos_old % bucketNum);
            int queue_size = get_total_size();
            if (!lane_id && first_size == 0 && queue_size > 0)
            {
                atomicCAS(first_pos, first_pos_old, first_pos_old + 1);
            }
        }

        __syncwarp();

#if (DQ_QUEUE_DIAG == true)
        if (!lane_id)
        {
            atomicAdd(&g_dq_queue_diag.read_calls, 1ull);
            if (read_num > 0)
            {
                atomicAdd(&g_dq_queue_diag.read_success, 1ull);
                atomicAdd(&g_dq_queue_diag.records, (unsigned long long)read_num);
            }
            else
            {
                atomicAdd(&g_dq_queue_diag.read_empty, 1ull);
                if (diag_queue_size <= 0)
                    atomicAdd(&g_dq_queue_diag.empty_no_work, 1ull);
                else if (diag_available <= 0)
                    atomicAdd(&g_dq_queue_diag.empty_unpublished, 1ull);
                else
                    atomicAdd(&g_dq_queue_diag.empty_published, 1ull);
            }
        }
#endif
        return (read_num == 0) ? READ_EMPTY : READ_SUCCESS;
    }

    __device__ write_status write(eletype *node_out, int &write_num, int bid, int wid, int lane_id, unsigned *debug_time)
    {
        int first_pos_old = *((volatile int *)first_pos);
        VALUE_TYPE base = (VALUE_TYPE)((long long)first_pos_old * (long long)delta);
        for (int i = 0; i < write_num; i += WARP_SIZE)
        {
            int out_pos = i + lane_id;

            int dst_bucket_id = -1;
            int write_pos = 0;

            if (out_pos < write_num)
            {
                dst_bucket_id = (int)((node_out[out_pos].get_data() - base) / delta);
                if (dst_bucket_id < 0)
                {
                    dst_bucket_id = 0;
#if (DQ_CLAMP_DIAG == true)
                    atomicAdd(&g_dq_clamp, 1ull);
#endif
                }
                if (dst_bucket_id >= bucketNum) dst_bucket_id = bucketNum - 1;
                dst_bucket_id = (first_pos_old + dst_bucket_id) % bucketNum;
            }

            unsigned active_mask = __ballot_sync(FULL_MASK, dst_bucket_id != -1);
            unsigned write_mask = __match_any_sync(active_mask, dst_bucket_id);
            int leader_lane = find_ms_bit(write_mask);
            write_pos = count_bit(set_bits(write_mask, 0, lane_id, 32));
            int write_bucket_num = count_bit(write_mask);

            int current_reserve = 0;
            if (out_pos < write_num && lane_id == leader_lane)
            {
                current_reserve = atomicAdd(&write_reserve[dst_bucket_id], write_bucket_num);
            }
            __syncwarp();
            current_reserve = __shfl_sync(write_mask, current_reserve, leader_lane);

            int global_idx = get_bucket_addr((current_reserve + write_pos) % total_size, dst_bucket_id);
            int block_idx = global_idx / DQ_MEM_BLOCK_SIZE;
            unsigned block_mask = __match_any_sync(write_mask, block_idx);
            int block_leader_lane = find_ms_bit(block_mask);
            int block_write_num = count_bit(block_mask);

            if (out_pos < write_num)
                data[global_idx] = node_out[out_pos];

            // Order payload stores before publishing block completion to manager warps.
            __threadfence();
            __syncwarp();
            if (out_pos < write_num && lane_id == block_leader_lane)
            {
                atomicAdd(&block_write_done[block_idx], block_write_num);
            }
            __syncwarp();
        }

        return WRITE_SUCCESS;
    }

    __device__ void manager_run(int manager_id, int lane_id)
    {
        int old_write_reserve = *((volatile int *)&write_reserve[manager_id]);
#if (DQ_QUEUE_DIAG == true)
        if (!lane_id)
        {
            atomicAdd(&g_dq_queue_diag.manager_calls, 1ull);
            if (old_write_reserve > read_pos[manager_id])
                atomicAdd(&g_dq_queue_diag.manager_pending, 1ull);
        }
#endif
        if (old_write_reserve > read_pos[manager_id])
        {
            int start_block_idx = read_pos[manager_id] / DQ_MEM_BLOCK_SIZE;
            int end_block_idx = old_write_reserve / DQ_MEM_BLOCK_SIZE;

            int nofull_block_lane = 0;
            int nofull_block_write_done = 0;

            int i = start_block_idx;
            for (; i < end_block_idx + 1; i += WARP_SIZE)
            {
                int block_idx = i + lane_id;
                int current_write_done = ((volatile int *)block_write_done)[get_block_addr(block_idx % total_block_size, manager_id)];
                bool block_valid = i < end_block_idx;
                bool block_nofull = true;

                if (block_valid)
                    block_nofull = current_write_done != DQ_MEM_BLOCK_SIZE;

                unsigned nofull_mask = __ballot_sync(FULL_MASK, block_nofull);
                __syncwarp();
                if (nofull_mask != 0)
                {
                    nofull_block_lane = find_nth_bit(nofull_mask, 0, 1);
                    nofull_block_write_done = __shfl_sync(FULL_MASK, current_write_done, nofull_block_lane);
                    break;
                }
            }
            int nofull_block_idx = i + nofull_block_lane;

            int bucket_addr = nofull_block_idx * DQ_MEM_BLOCK_SIZE;
            if (nofull_block_idx == end_block_idx)
            {
                if (nofull_block_write_done + bucket_addr == old_write_reserve)
                {
                    if (read_pos[manager_id] < old_write_reserve)
                        read_pos[manager_id] = old_write_reserve;
                }
                else
                {
                    if (read_pos[manager_id] < bucket_addr)
                        read_pos[manager_id] = bucket_addr;
                }
            }
            else
            {
                if (read_pos[manager_id] < bucket_addr)
                    read_pos[manager_id] = bucket_addr;
            }
            __syncwarp();
            __threadfence();
        }
    }

    __device__ __forceinline__ int get_bucket_size(int dst_bucket_id)
    {
        return ((volatile int *)write_reserve)[dst_bucket_id] - ((volatile int *)bucket_read_done)[dst_bucket_id];
    }

    __device__ int get_total_size()
    {
        int total_read_size = 0;
        for (int i = 0; i < bucketNum; i++)
        {
            total_read_size += ((volatile int *)write_reserve)[i] - ((volatile int *)bucket_read_done)[i];
        }
        return total_read_size;
    }

    __device__ __forceinline__ int get_queue_size()
    {
        int total_read_size = 0;
        for (int i = 0; i < bucketNum; i++)
        {
            total_read_size += ((volatile int *)write_reserve)[i];
        }
        return total_read_size - *((volatile int *)read_done);
    }

    __device__ __forceinline__ int get_available_queue_size()
    {
        int total_available = 0;
        for (int i = 0; i < bucketNum; i++)
        {
            const int available = ((volatile int *)read_pos)[i] - ((volatile int *)read_ptr)[i];
            if (available > 0)
                total_available += available;
        }
        return total_available;
    }

    __device__ void update_done(int on_the_fly_num)
    {
        atomicAdd(read_done, on_the_fly_num);
    }

    __device__ void update_local_info(int lane_id)
    {
        extern __shared__ int s[];
        int *local_read_pos = s + shmem_offset + 2 * bucketNum * WARP_NUM_PER_BLOCK;

        for (int i = lane_id; i < bucketNum; i += WARP_SIZE)
        {
            local_read_pos[i] = ((volatile int *)read_pos)[i];
        }
        __syncwarp();
    }

    int get_shm_size()
    {
        return 2 * bucketNum * WARP_NUM_PER_BLOCK * (int)sizeof(int) + bucketNum * (int)sizeof(int);
    }
};

#undef DQ_READ_MIN
