// Keep provider-specific inline verbs and ABI-sized structs behind this boundary.
#include <infiniband/verbs.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dlfcn.h>
#include <errno.h>

struct port {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
};
struct address {
    uint32_t qpn, psn;
    uint16_t lid;
    uint8_t mtu, ethernet, gid[16];
};
struct queue {
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    int preceding_read;
};
struct piece {
    uint64_t local, remote;
    uint32_t length, lkey, rkey;
};

_Static_assert(sizeof(struct address) == 28, "address ABI");
_Static_assert(sizeof(struct piece) == 32, "piece ABI");

void kr_close(struct port *p) {
    if (p->pd && ibv_dealloc_pd(p->pd))
        return;
    if (p->ctx)
        ibv_close_device(p->ctx);
    free(p);
}
int kr_open(const char *name, uint8_t index, struct port **out, struct address *a) {
    int count, rc = ENODEV;
    struct port *p = calloc(1, sizeof(*p));
    if (!p)
        return ENOMEM;
    struct ibv_device **list = ibv_get_device_list(&count);
    if (!list) {
        free(p);
        return errno ?: ENODEV;
    }
    for (int i = 0; i < count; ++i) {
        if (!strcmp(ibv_get_device_name(list[i]), name)) {
            p->ctx = ibv_open_device(list[i]);
            if (!p->ctx)
                rc = errno ?: ENODEV;
            break;
        }
    }
    ibv_free_device_list(list);
    if (!p->ctx)
        goto fail;
    struct ibv_port_attr attr;
    rc = ibv_query_port(p->ctx, 1, &attr);
    if (rc)
        goto fail;
    if (attr.state != IBV_PORT_ACTIVE) {
        rc = ENETDOWN;
        goto fail;
    }
    a->lid = attr.lid;
    a->mtu = attr.active_mtu;
    a->ethernet = attr.link_layer == IBV_LINK_LAYER_ETHERNET;
    if (a->ethernet) {
        union ibv_gid gid;
        rc = ibv_query_gid(p->ctx, 1, index, &gid);
        if (rc)
            goto fail;
        if (!memcmp(gid.raw, (uint8_t[16]){0}, 16)) {
            rc = EADDRNOTAVAIL;
            goto fail;
        }
        memcpy(a->gid, gid.raw, 16);
    }
    p->pd = ibv_alloc_pd(p->ctx);
    if (!p->pd) {
        rc = errno ?: ENOMEM;
        goto fail;
    }
    *out = p;
    return 0;
fail:
    kr_close(p);
    return rc;
}

// Use the device primary context for VMM and IPC exports, since registration workers need not
// inherit a CUDA context. The MR retains its own reference to the dma-buf.
static struct ibv_mr *gpu_mr(struct port *p, uint64_t addr, size_t len, int ordinal, int access,
                             int *dma_status) {
    // CUDA result codes are positive, provider and loader errors are negative errno.
    *dma_status = -ENOSYS;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        return NULL;
    int (*retain)(void **, int) = dlsym(lib, "cuDevicePrimaryCtxRetain");
    int (*release)(int) = dlsym(lib, "cuDevicePrimaryCtxRelease_v2");
    int (*push)(void *) = dlsym(lib, "cuCtxPushCurrent_v2");
    int (*pop)(void **) = dlsym(lib, "cuCtxPopCurrent_v2");
    int (*export_fd)(void *, uint64_t, size_t, int, uint64_t) =
        dlsym(lib, "cuMemGetHandleForAddressRange");
    struct ibv_mr *mr = NULL;
    void *ctx = NULL;
    if (retain && release && push && pop && export_fd) {
        *dma_status = retain(&ctx, ordinal);
        if (*dma_status == 0) {
            *dma_status = push(ctx);
            if (*dma_status == 0) {
                int fd = -1;
                *dma_status = export_fd(&fd, addr, len, 1, 0);
                if (*dma_status == 0) {
                    errno = 0;
                    mr = ibv_reg_dmabuf_mr(p->pd, 0, len, addr, fd, access);
                    if (!mr)
                        *dma_status = -(errno ?: EIO);
                    close(fd);
                }
                pop(&ctx);
            }
            release(ordinal);
        }
    }
    dlclose(lib);
    return mr;
}

struct registration {
    struct ibv_mr *mr;
    uint32_t lkey, rkey;
    int dma_status;
};
_Static_assert(sizeof(struct registration) == 24, "registration ABI");

int kr_register(struct port *p, uint64_t addr, size_t len, int gpu, struct registration *out) {
    int flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    struct ibv_mr *mr = gpu >= 0 ? gpu_mr(p, addr, len, gpu, flags, &out->dma_status) : NULL;
    if (!mr) {
        errno = 0;
        mr = ibv_reg_mr(p->pd, (void *)(uintptr_t)addr, len, flags);
        if (!mr)
            return errno ?: EIO;
    }
    out->mr = mr;
    out->lkey = mr->lkey;
    out->rkey = mr->rkey;
    return 0;
}
int kr_deregister(struct ibv_mr *mr) { return ibv_dereg_mr(mr); }

int kr_destroy(struct queue *q) {
    if (q->qp) {
        int rc = ibv_destroy_qp(q->qp);
        if (rc)
            return rc;
        // A retry after CQ teardown failure must not revisit the freed QP.
        q->qp = NULL;
    }
    if (q->cq) {
        int rc = ibv_destroy_cq(q->cq);
        if (rc)
            return rc;
    }
    free(q);
    return 0;
}
int kr_create(struct port *p, struct queue **out, struct address *a, int depth) {
    struct queue *q = calloc(1, sizeof(*q));
    if (!q)
        return ENOMEM;
    q->cq = ibv_create_cq(p->ctx, depth + 1, NULL, NULL, 0);
    if (!q->cq) {
        int rc = errno ?: EIO;
        free(q);
        return rc;
    }
    struct ibv_qp_init_attr init = {
        .send_cq = q->cq,
        .recv_cq = q->cq,
        .qp_type = IBV_QPT_RC,
        .cap = {.max_send_wr = depth, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1}};
    q->qp = ibv_create_qp(p->pd, &init);
    if (!q->qp) {
        int rc = errno ?: EIO;
        kr_destroy(q);
        return rc;
    }
    struct ibv_qp_attr attr = {.qp_state = IBV_QPS_INIT,
                               .port_num = 1,
                               .qp_access_flags =
                                   IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ};
    int rc = ibv_modify_qp(q->qp, &attr,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc) {
        kr_destroy(q);
        return rc;
    }
    a->qpn = q->qp->qp_num;
    *out = q;
    return 0;
}
int kr_connect(struct queue *q, uint8_t index, const struct address *local,
               const struct address *remote) {
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_RTR,
        .dest_qp_num = remote->qpn,
        .rq_psn = remote->psn,
        .path_mtu = local->mtu < remote->mtu ? local->mtu : remote->mtu,
        .max_dest_rd_atomic = 8,
        .min_rnr_timer = 12,
        .ah_attr = {.dlid = remote->lid, .port_num = 1, .is_global = local->ethernet}};
    if (local->ethernet) {
        memcpy(attr.ah_attr.grh.dgid.raw, remote->gid, 16);
        attr.ah_attr.grh.sgid_index = index;
        attr.ah_attr.grh.hop_limit = 64;
    }
    int rc = ibv_modify_qp(q->qp, &attr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc)
        return rc;
    struct ibv_qp_attr rts = {.qp_state = IBV_QPS_RTS,
                              .sq_psn = local->psn,
                              .max_rd_atomic = 8,
                              .timeout = 17,
                              .retry_cnt = 6,
                              .rnr_retry = 6};
    return ibv_modify_qp(q->qp, &rts,
                         IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                             IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC);
}

// One doorbell per run. A partial post is fenced by destroying this QP.
int kr_post(struct queue *q, int read, const struct piece *pieces, size_t n, uint64_t token) {
    if (!n || n > 64 || token < n)
        return EINVAL;
    struct ibv_send_wr wr[64], *bad;
    struct ibv_sge sg[64];
    for (size_t i = 0; i < n; ++i) {
        const struct piece *s = pieces + i;
        sg[i] = (struct ibv_sge){.addr = s->local, .length = s->length, .lkey = s->lkey};
        // A read batch fences its last read to cover the unsignaled prefix.
        // The final read itself can still be outstanding when a write follows.
        unsigned flags = i + 1 == n ? IBV_SEND_SIGNALED : 0;
        if ((i + 1 == n && read) || (!i && !read && q->preceding_read))
            flags |= IBV_SEND_FENCE;
        wr[i] = (struct ibv_send_wr){.wr_id = token - n + i + 1,
                                     .next = i + 1 < n ? &wr[i + 1] : NULL,
                                     .sg_list = &sg[i],
                                     .num_sge = 1,
                                     .opcode = read ? IBV_WR_RDMA_READ : IBV_WR_RDMA_WRITE,
                                     .send_flags = flags,
                                     .wr.rdma = {.remote_addr = s->remote, .rkey = s->rkey}};
    }
    int rc = ibv_post_send(q->qp, wr, &bad);
    if (!rc)
        q->preceding_read = read;
    return rc;
}
int kr_poll(struct queue *q, uint64_t *token, unsigned *status, unsigned *vendor, int *read) {
    struct ibv_wc wc = {0};
    int n = ibv_poll_cq(q->cq, 1, &wc);
    if (n == 1) {
        *token = wc.wr_id;
        *status = wc.status;
        *vendor = wc.vendor_err;
        // Only the status, vendor error and request ID are valid on error.
        *read = -1;
        if (wc.status == IBV_WC_SUCCESS) {
            if (wc.opcode == IBV_WC_RDMA_READ)
                *read = 1;
            else if (wc.opcode == IBV_WC_RDMA_WRITE)
                *read = 0;
        }
    }
    return n;
}
