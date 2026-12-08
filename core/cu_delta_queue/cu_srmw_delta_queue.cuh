#pragma once
#include "common.h"
#include <cub/cub.cuh>

// Controlled M0 baseline for HPDC E1-A:
// Single-Reader Multi-Writer (SRMW) L2 Delta Queue.
//
// Shares the EXACT same multi-bucket array layout, block_write_done publication,
// warp-coalesced write(), and per-bucket manager_run() as l2_delta_queue (M1),
// but replaces decentralized MRMW worker atomicAdd(&read_ptr[b]) with a single
// centralized reader/distributor warp (manage_warp_id == bucketNum) that polls
// per-worker assignment slots and dispatches batches (mirroring ADDS's MTB SRMW).
//
// Comparing M0 (l2_srmw_delta_queue) vs. M1 (l2_delta_queue) under the identical
// locked persistent worker strictly isolates the MRMW contribution.

struct srmw_assignment
{
    int bucket_id;
    int start_pos;
    int count;
    int pad;
};

template <typename eletype>
struct l2_srmw_delta_queue
{
    static constexpr int DQ_MEM_BLOCK_SIZE = 512;
    static constexpr int MAX_WORK_WARPS = 4096;

    eletype *data;
    int *block_write_done;

    int *read_pos;
    int *read_ptr;
    int *bucket_read_done;
    int *write_reserve;

    int *read_done;
    int *first_pos;
    int *run_begin;

    // Centralized SRMW assignment mailbox (one slot per worker warp)
    // assign_state[gwid]: 0 = ready for work, 1 = assigned by distributor
    int *assign_state;
    srmw_assignment *assign_desc;
    int *rr_cursor;
    int active_work_warps;

    int total_size;
    int total_block_size;
    int shmem_offset;

    VALUE_TYPE delta;
    int bucketNum;
    int batchSize;
    int bucket_max;

    init_status host_init(int max_size, mlmq_mdata &mdata, eletype init_limits, mlmq_setup setup)
    {
        bucketNum = setup.s_BNUM;
        batchSize = setup.s_l2_batch_size;
        bucket_max = setup.s_BUCKET_MAX;
        active_work_warps = MAX_WORK_WARPS;

        int all_total_size = max_size / (int)sizeof(eletype);
        int all_total_block_size = all_total_size / DQ_MEM_BLOCK_SIZE;
        cudaMalloc(&data, sizeof(eletype) * all_total_size);
        cudaMemset(data, 0, sizeof(eletype) * all_total_size);
        cudaMalloc(&block_write_done, sizeof(int) * all_total_block_size);
        cudaMemset(block_write_done, 0, sizeof(int) * all_total_block_size);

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

        cudaMalloc(&read_done, sizeof(int));
        cudaMemset(read_done, 0, sizeof(int));
        cudaMalloc(&first_pos, sizeof(int));
        cudaMemset(first_pos, 0, sizeof(int));
        cudaMalloc(&run_begin, sizeof(int));
        cudaMemset(run_begin, 0, sizeof(int));

        cudaMalloc(&assign_state, sizeof(int) * MAX_WORK_WARPS);
        cudaMemset(assign_state, 0, sizeof(int) * MAX_WORK_WARPS);
        cudaMalloc(&assign_desc, sizeof(srmw_assignment) * MAX_WORK_WARPS);
        cudaMemset(assign_desc, 0, sizeof(srmw_assignment) * MAX_WORK_WARPS);
        cudaMalloc(&rr_cursor, sizeof(int));
        cudaMemset(rr_cursor, 0, sizeof(int));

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

        cudaMemset(read_done, 0, sizeof(int));
        cudaMemset(first_pos, 0, sizeof(int));
        cudaMemset(run_begin, 0, sizeof(int));

        cudaMemset(assign_state, 0, sizeof(int) * MAX_WORK_WARPS);
        cudaMemset(assign_desc, 0, sizeof(srmw_assignment) * MAX_WORK_WARPS);
        cudaMemset(rr_cursor, 0, sizeof(int));

        shmem_offset = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK / (int)sizeof(int);
        delta = (setup.s_l2_delta > 0) ? setup.s_l2_delta : (VALUE_TYPE)1;

        return INIT_SUCCESS;
    }

    void set_active_work_warps(int n_warps)
    {
        active_work_warps = (n_warps < MAX_WORK_WARPS) ? n_warps : MAX_WORK_WARPS;
    }

    __device__ init_status device_init(int bid, int wid, int lane_id)
    {
        return INIT_SUCCESS;
    }

    // bucketNum publication warps + 1 centralized SRMW reader/distributor warp
    __host__ __device__ int manage_warp_num()
    {
        return bucketNum + 1;
    }

    __device__ __forceinline__ int get_bucket_addr(int bucket_addr, int dst_bucket_id)
    {
        return bucket_addr + dst_bucket_id * total_size;
    }

    __device__ __forceinline__ int get_block_addr(int block_addr, int dst_bucket_id)
    {
        return block_addr + dst_bucket_id * total_block_size;
    }

    // Worker read: NEVER touches global read_ptr; consumes only the batch
    // dispatched by the single centralized distributor warp.
    __device__ read_status read(eletype *node_in, int &read_num, int bid, int wid, int lane_id, unsigned *debug_time)
    {
        const int gwid = bid * WARP_NUM_PER_BLOCK + wid;
        read_num = 0;

        int st = 0;
        if (!lane_id)
            st = atomicAdd(&assign_state[gwid], 0);
        st = __shfl_sync(FULL_MASK, st, 0);
        if (st != 1)
            return READ_EMPTY;

        int b_id = 0, s_pos = 0, cnt = 0;
        if (!lane_id)
        {
            srmw_assignment d = assign_desc[gwid];
            b_id = d.bucket_id;
            s_pos = d.start_pos;
            cnt = d.count;
        }
        b_id = __shfl_sync(FULL_MASK, b_id, 0);
        s_pos = __shfl_sync(FULL_MASK, s_pos, 0);
        cnt = __shfl_sync(FULL_MASK, cnt, 0);

        for (int cpy = lane_id; cpy < cnt; cpy += WARP_SIZE)
        {
            node_in[cpy] = data[get_bucket_addr((s_pos + cpy) % total_size, b_id)];
        }
        read_num = cnt;
        __syncwarp();

        if (!lane_id)
        {
            // Clear block_write_done if this batch crossed a DQ_MEM_BLOCK_SIZE boundary
            int end_pos = s_pos + cnt;
            int first_blk = s_pos / DQ_MEM_BLOCK_SIZE;
            int last_blk = (end_pos - 1) / DQ_MEM_BLOCK_SIZE;
            for (int blk = first_blk; blk <= last_blk; ++blk)
            {
                if ((blk + 1) * DQ_MEM_BLOCK_SIZE <= end_pos)
                    block_write_done[get_block_addr(blk % total_block_size, b_id)] = 0;
            }
            atomicAdd(&bucket_read_done[b_id], cnt);
            __threadfence();
            atomicExch(&assign_state[gwid], 0);
        }
        __syncwarp();
        return (read_num > 0) ? READ_SUCCESS : READ_EMPTY;
    }

    // Identical warp-coalesced multi-writer path to l2_delta_queue (MRMW)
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
                if (dst_bucket_id < 0) dst_bucket_id = 0;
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
                current_reserve = atomicAdd(&write_reserve[dst_bucket_id], write_bucket_num);
            __syncwarp();
            current_reserve = __shfl_sync(write_mask, current_reserve, leader_lane);

            int global_idx = get_bucket_addr((current_reserve + write_pos) % total_size, dst_bucket_id);
            int block_idx = global_idx / DQ_MEM_BLOCK_SIZE;
            unsigned block_mask = __match_any_sync(write_mask, block_idx);
            int block_leader_lane = find_ms_bit(block_mask);
            int block_write_num = count_bit(block_mask);

            if (out_pos < write_num)
                data[global_idx] = node_out[out_pos];

            __threadfence();
            __syncwarp();
            if (out_pos < write_num && lane_id == block_leader_lane)
                atomicAdd(&block_write_done[block_idx], block_write_num);
            __syncwarp();
        }
        return WRITE_SUCCESS;
    }

    // Single centralized SRMW reader/distributor (manager_id == bucketNum)
    __device__ void distributor_run(int lane_id)
    {
        if (lane_id != 0) return;

        int fp = *((volatile int *)first_pos);
        // Advance first_pos if the front bucket is completely drained & other buckets have work
        int front = fp % bucketNum;
        int front_rem = ((volatile int *)write_reserve)[front] - ((volatile int *)bucket_read_done)[front];
        if (front_rem == 0 && get_total_size() > 0)
        {
            fp++;
            *first_pos = fp;
            __threadfence();
        }

        // Round-robin scan worker warp slots and dispatch available batches from the active window
        int cursor = *rr_cursor;
        int n_warps = active_work_warps;
        if (cursor < 0 || cursor >= n_warps) cursor = 0;

        int scanned = 0;
        while (scanned < n_warps)
        {
            int gwid = cursor;
            cursor = (cursor + 1 >= n_warps) ? 0 : (cursor + 1);
            scanned++;

            if (((volatile int *)assign_state)[gwid] != 0)
                continue;

            // Find highest-priority readable bucket in [fp, fp + bucket_max)
            int chosen_b = -1;
            int avail = 0;
            for (int off = 0; off < bucket_max; ++off)
            {
                int b = (fp + off) % bucketNum;
                int pub = ((volatile int *)read_pos)[b];
                int cur = read_ptr[b]; // single reader: no atomic needed!
                if (pub > cur)
                {
                    chosen_b = b;
                    avail = pub - cur;
                    break;
                }
            }
            if (chosen_b < 0)
                break;

            int cnt = (avail > batchSize) ? batchSize : avail;
            int start = read_ptr[chosen_b];
            read_ptr[chosen_b] = start + cnt;

            srmw_assignment d;
            d.bucket_id = chosen_b;
            d.start_pos = start;
            d.count = cnt;
            d.pad = 0;
            assign_desc[gwid] = d;
            __threadfence();
            atomicExch(&assign_state[gwid], 1);
        }
        *rr_cursor = cursor;
    }

    __device__ void manager_run(int manager_id, int lane_id)
    {
        if (manager_id == bucketNum)
        {
            distributor_run(lane_id);
            return;
        }

        int old_write_reserve = *((volatile int *)&write_reserve[manager_id]);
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

    __device__ int get_total_size()
    {
        int total_read_size = 0;
        for (int i = 0; i < bucketNum; i++)
            total_read_size += ((volatile int *)write_reserve)[i] - ((volatile int *)bucket_read_done)[i];
        return total_read_size;
    }

    __device__ __forceinline__ int get_queue_size()
    {
        int total_read_size = 0;
        for (int i = 0; i < bucketNum; i++)
            total_read_size += ((volatile int *)write_reserve)[i];
        return total_read_size - *((volatile int *)read_done);
    }

    __device__ __forceinline__ int get_available_queue_size()
    {
        int total_available = 0;
        for (int i = 0; i < bucketNum; i++)
        {
            const int available = ((volatile int *)read_pos)[i] - ((volatile int *)read_ptr)[i];
            if (available > 0) total_available += available;
        }
        return total_available;
    }

    __device__ void update_done(int on_the_fly_num)
    {
        atomicAdd(read_done, on_the_fly_num);
    }

    __device__ void update_local_info(int lane_id)
    {
        // SRMW distributor reads global read_pos directly; no per-block cache needed.
    }

    int get_shm_size()
    {
        return 0;
    }
};
