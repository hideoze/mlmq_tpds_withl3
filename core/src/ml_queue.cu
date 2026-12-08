#pragma once

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
init_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
init_host(int max_size, eletype init_limits_in, mlmq_setup setup)
{
    init_limits = init_limits_in;
    min_read_gra = setup.s_min_read_gra;

    cudaMalloc((void **)&run_begin, sizeof(int));
    cudaMemset(run_begin, 0, sizeof(int));

    mdata.l1_queue_offset = 0;
    if (typeid(l1_queue_type) == typeid(l1_none_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_none_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_vector_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_vector_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_near_far_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_near_far_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_filter_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_filter_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_filter_queue_new<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_filter_queue_new<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_hop_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_hop_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_SLF_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_SLF_queue<eletype>);
    else
    {
        printf("l1 type not supported!\n");
        return INIT_FAILED;
    }

    // Fixed Defect 3: offset is 1x l1_bufsize_perwarp * WARP_NUM_PER_BLOCK, matching get_shm_size()
    mdata.l2_queue_offset = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK;
    mdata.l2_bufsize_extra = 0;

    if (typeid(l2_queue_type) == typeid(l2_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2;
        mdata.l2_bufsize_extra = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_batch_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_multi_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2;
        mdata.l2_bufsize_extra = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_delta_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2 * setup.s_BNUM;
        mdata.l2_bufsize_extra = (int)sizeof(int) * setup.s_BNUM;
    }
    else if (typeid(l2_queue_type) == typeid(l2_srmw_delta_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = 0;
        mdata.l2_bufsize_extra = 0;
    }
    else if (typeid(l2_queue_type) == typeid(l2_bgpq_queue<eletype>) ||
             typeid(l2_queue_type) == typeid(l2_multi_queue<eletype>) ||
             typeid(l2_queue_type) == typeid(l2_multi_queue_c2s<eletype>))
    {
        mdata.l2_bufsize_perwarp = setup.s_l2_batch_size * (int)sizeof(eletype) * 6;
    }
    else
    {
        printf("l2 type not supported!\n");
        return INIT_FAILED;
    }

    init_status status = q2.host_init(max_size, mdata, init_limits, setup);
    if (status == INIT_FAILED)
    {
        printf("q2 initialization failed!\n");
        return INIT_FAILED;
    }
    return INIT_SUCCESS;
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
init_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
reinit_host(int max_size, eletype init_limits_in, mlmq_setup setup)
{
    init_limits = init_limits_in;
    min_read_gra = setup.s_min_read_gra;

    cudaMemset(run_begin, 0, sizeof(int));

    mdata.l1_queue_offset = 0;
    if (typeid(l1_queue_type) == typeid(l1_none_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_none_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_vector_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_vector_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_near_far_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_near_far_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_filter_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_filter_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_filter_queue_new<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_filter_queue_new<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_hop_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_hop_queue<eletype>);
    else if (typeid(l1_queue_type) == typeid(l1_SLF_queue<eletype>))
        mdata.l1_bufsize_perwarp = (int)sizeof(l1_SLF_queue<eletype>);
    else
    {
        printf("l1 type not supported!\n");
        return INIT_FAILED;
    }

    mdata.l2_queue_offset = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK;
    mdata.l2_bufsize_extra = 0;

    if (typeid(l2_queue_type) == typeid(l2_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2;
        mdata.l2_bufsize_extra = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_batch_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_multi_vector_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2;
        mdata.l2_bufsize_extra = (int)sizeof(int);
    }
    else if (typeid(l2_queue_type) == typeid(l2_delta_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = (int)sizeof(int) * 2 * setup.s_BNUM;
        mdata.l2_bufsize_extra = (int)sizeof(int) * setup.s_BNUM;
    }
    else if (typeid(l2_queue_type) == typeid(l2_srmw_delta_queue<eletype>))
    {
        mdata.l2_bufsize_perwarp = 0;
        mdata.l2_bufsize_extra = 0;
    }
    else if (typeid(l2_queue_type) == typeid(l2_bgpq_queue<eletype>) ||
             typeid(l2_queue_type) == typeid(l2_multi_queue<eletype>) ||
             typeid(l2_queue_type) == typeid(l2_multi_queue_c2s<eletype>))
    {
        mdata.l2_bufsize_perwarp = setup.s_l2_batch_size * (int)sizeof(eletype) * 6;
    }
    else
    {
        printf("l2 type not supported!\n");
        return INIT_FAILED;
    }

    init_status status = q2.host_reinit(max_size, mdata, init_limits, setup);
    if (status == INIT_FAILED)
    {
        printf("q2 reinitialization failed!\n");
        return INIT_FAILED;
    }
    return INIT_SUCCESS;
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
int ml_queue<eletype, l1_queue_type, l2_queue_type> :: get_shm_size()
{
    int shm_size = mdata.l1_bufsize_perwarp * WARP_NUM_PER_BLOCK
                 + mdata.l2_bufsize_perwarp * WARP_NUM_PER_BLOCK
                 + mdata.l2_bufsize_extra;
    return shm_size;
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ init_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
init_device(int bid, int wid, int lane_id, mlmq_setup setup)
{
    init_status status;
    extern __shared__ int s[];
    l1_queue_type *q1 = (l1_queue_type *)(s);
    status = q1[wid].init(wid, lane_id, init_limits, setup);
    if (status != INIT_SUCCESS) return status;

    status = q2.device_init(bid, wid, lane_id);
    if (status != INIT_SUCCESS) return status;

    return INIT_SUCCESS;
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ read_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
read(eletype *node_in, int &read_num, int &on_the_fly_num,
     int bid, int wid, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
     , cycle_breakdown_record *cb
#endif
)
{
#if (ACCESS_THROUGH == true)
    read_num = 0;
    while (read_num < min_read_gra)
    {
        int new_read_num = 0;
#if (CYCLE_BREAKDOWN == true)
        unsigned long long t0 = (cb && !lane_id) ? clock64() : 0ull;
#endif
        read_status l2_status = q2.read(node_in + read_num, new_read_num, bid, wid, lane_id, debug_time);
#if (CYCLE_BREAKDOWN == true)
        if (cb && !lane_id)
        {
            unsigned long long dt = clock64() - t0;
            if (new_read_num > 0) cb->l2_cycles += dt;
            else cb->idle_cycles += dt;
        }
#endif
        __syncwarp();
        read_num += new_read_num;
        on_the_fly_num += new_read_num;
        if (!new_read_num) break;
    }
#else
    read_num = 0;
    int local_read_num;
    int buffer_num;
    while (read_num < min_read_gra)
    {
        extern __shared__ int s[];
        l1_queue_type *q1 = (l1_queue_type *)(s);
        local_read_num = 0;
#if (CYCLE_BREAKDOWN == true)
        unsigned long long t_l1 = (cb && !lane_id) ? clock64() : 0ull;
#endif
        read_status l1_status = q1[wid].read(node_in + read_num, local_read_num, lane_id);
#if (CYCLE_BREAKDOWN == true)
        if (cb && !lane_id) cb->l0_l1_cycles += clock64() - t_l1;
#endif
        read_num += local_read_num;

        __syncwarp();
        if (local_read_num == 0)
        {
            buffer_num = 0;
#if (CYCLE_BREAKDOWN == true)
            unsigned long long t_l2 = (cb && !lane_id) ? clock64() : 0ull;
#endif
            read_status l2_status = q2.read(q1[wid].buffer, buffer_num, bid, wid, lane_id, debug_time);
#if (CYCLE_BREAKDOWN == true)
            if (cb && !lane_id)
            {
                unsigned long long dt = clock64() - t_l2;
                if (l2_status == READ_SUCCESS) cb->l2_cycles += dt;
                else cb->idle_cycles += dt;
            }
#endif
            on_the_fly_num += buffer_num;
            __syncwarp();

            if (l2_status == READ_SUCCESS)
            {
#if (CYCLE_BREAKDOWN == true)
                unsigned long long t_tr = (cb && !lane_id) ? clock64() : 0ull;
#endif
                int tmp_buffer_num = 0;
                __shared__ eletype buffer2[WARP_NUM_PER_BLOCK * l2_batch_size];
                eletype *buffer2_ptr = buffer2 + l2_batch_size * wid;
                write_status l1_write_status = q1[wid].write(q1[wid].buffer, buffer2_ptr, buffer_num, tmp_buffer_num, lane_id, debug_time);
                __syncwarp();

                if (l1_write_status == WRITE_SUCCESS)
                {
                    if (tmp_buffer_num > 0)
                        q2.write(buffer2_ptr, tmp_buffer_num, bid, wid, lane_id, debug_time);
                    local_read_num = 0;
                    l1_status = q1[wid].read(node_in + read_num, local_read_num, lane_id);
                    read_num += local_read_num;
                }
                else
                {
                    for (int i = lane_id; i < tmp_buffer_num; i += WARP_SIZE)
                        node_in[read_num + i] = buffer2_ptr[i];
                    read_num += tmp_buffer_num;
                    __syncwarp();
                    if (!tmp_buffer_num)
                        break;
                }
#if (CYCLE_BREAKDOWN == true)
                if (cb && !lane_id) cb->transfer_cycles += clock64() - t_tr;
#endif
                __syncwarp();
            }
            else
            {
                __syncwarp();
                break;
            }
        }
    }
#endif

    __syncwarp();
    return (!read_num) ? READ_EMPTY : READ_SUCCESS;
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ write_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
write(eletype *node_out, int &write_num,
      int bid, int wid, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
      , cycle_breakdown_record *cb
#endif
)
{
#if (ACCESS_THROUGH == true)
#if (CYCLE_BREAKDOWN == true)
    unsigned long long t_l2 = (cb && !lane_id) ? clock64() : 0ull;
#endif
    write_status l2_status = q2.write(node_out, write_num, bid, wid, lane_id, debug_time);
#if (CYCLE_BREAKDOWN == true)
    if (cb && !lane_id) cb->l2_cycles += clock64() - t_l2;
#endif
    return l2_status;
#else
    extern __shared__ int s[];
    l1_queue_type *q1 = (l1_queue_type *)(s);

    int buffer_num = 0;
#if (CYCLE_BREAKDOWN == true)
    unsigned long long t_l1 = (cb && !lane_id) ? clock64() : 0ull;
#endif
    write_status l1_status = q1[wid].write(node_out, q1[wid].buffer, write_num, buffer_num, lane_id, debug_time);
#if (CYCLE_BREAKDOWN == true)
    if (cb && !lane_id) cb->l0_l1_cycles += clock64() - t_l1;
#endif
    __syncwarp();

    if (buffer_num > 0)
    {
#if (CYCLE_BREAKDOWN == true)
        unsigned long long t_tr = (cb && !lane_id) ? clock64() : 0ull;
#endif
#if (ALG1_COOP == true)
        // Full Algorithm 1: cooperative batch write-back of overflow buffer b2 to L2
        write_status l2_status = q2.write(q1[wid].buffer, buffer_num, bid, wid, lane_id, debug_time);
#else
        // M4 Naive pass-through ablation (R3-2 / R3-3):
        // No batch spill aggregation; overflow items are pushed element-by-element to L2.
        write_status l2_status = WRITE_SUCCESS;
        for (int k = 0; k < buffer_num; ++k)
        {
            int one = 1;
            l2_status = q2.write(q1[wid].buffer + k, one, bid, wid, lane_id, debug_time);
            __syncwarp();
        }
#endif
#if (CYCLE_BREAKDOWN == true)
        if (cb && !lane_id) cb->transfer_cycles += clock64() - t_tr;
#endif
        __syncwarp();
        return l2_status;
    }
    return WRITE_SUCCESS;
#endif
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ write_status ml_queue<eletype, l1_queue_type, l2_queue_type> ::
write_through(eletype *node_out, int &write_num, int bid, int wid, int lane_id, unsigned *debug_time)
{
    return q2.write(node_out, write_num, bid, wid, lane_id, debug_time);
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ int ml_queue<eletype, l1_queue_type, l2_queue_type> :: get_global_queue_size()
{
    return q2.get_queue_size();
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ int ml_queue<eletype, l1_queue_type, l2_queue_type> :: get_available_queue_size()
{
    return q2.get_available_queue_size();
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ int ml_queue<eletype, l1_queue_type, l2_queue_type> :: get_local_queue_size(int wid)
{
    extern __shared__ int s[];
    l1_queue_type *q1 = (l1_queue_type *)(s);
    return q1[wid].get_queue_size();
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ void ml_queue<eletype, l1_queue_type, l2_queue_type> :: update_done(int on_the_fly_num)
{
    q2.update_done(on_the_fly_num);
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ void ml_queue<eletype, l1_queue_type, l2_queue_type> :: l2_manager(int wid, int lane_id)
{
    q2.manager_run(wid, lane_id);
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__device__ void ml_queue<eletype, l1_queue_type, l2_queue_type> :: update_local_info(int lane_id)
{
    q2.update_local_info(lane_id);
}

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
__host__ __device__ int ml_queue<eletype, l1_queue_type, l2_queue_type> :: manage_warp_num()
{
    return q2.manage_warp_num();
}
