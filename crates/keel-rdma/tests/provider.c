// Exercise the actual verbs work-request builder with a CPU provider vtable.
#include <infiniband/verbs.h>
#include <assert.h>
#include <errno.h>
static int qp_drops, cq_drops;
static int destroy_qp(struct ibv_qp *qp) {
    assert(qp && !cq_drops);
    return ++qp_drops == 1 ? EBUSY : 0;
}
static int destroy_cq(struct ibv_cq *cq) {
    assert(cq && qp_drops == 2);
    return ++cq_drops == 1 ? EBUSY : 0;
}
#define ibv_destroy_qp destroy_qp
#define ibv_destroy_cq destroy_cq
#include "../src/verbs.c"

static int fail_at, count, read_op, leading_fence;
static enum ibv_wc_status completion_status = IBV_WC_REM_ACCESS_ERR;
static uint64_t signaled;
static int send_chain(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad) {
    assert(qp);
    for (; wr; wr = wr->next) {
        if (count == fail_at) {
            *bad = wr;
            return ENOMEM;
        }
        assert(wr->num_sge == 1 && wr->sg_list->length == 4096);
        assert(wr->sg_list->addr == 4096u * (count + 1));
        assert(wr->sg_list->lkey == 32);
        assert(wr->wr.rdma.remote_addr == 8192u * (count + 1));
        assert(wr->wr.rdma.rkey == 64);
        assert(wr->opcode == (read_op ? IBV_WR_RDMA_READ : IBV_WR_RDMA_WRITE));
        assert(wr->wr_id == 999u - 63 + count);
        assert(!!(wr->send_flags & IBV_SEND_FENCE) ==
               ((!count && leading_fence) || (!wr->next && read_op)));
        if (wr->next) {
            assert(!(wr->send_flags & IBV_SEND_SIGNALED));
        } else {
            assert(wr->send_flags & IBV_SEND_SIGNALED);
            signaled = wr->wr_id;
        }
        ++count;
    }
    return 0;
}
static int poll_one(struct ibv_cq *cq, int n, struct ibv_wc *wc) {
    assert(cq && n == 1);
    if (!signaled)
        return 0;
    *wc = (struct ibv_wc){.wr_id = signaled,
                          .status = completion_status,
                          .opcode = read_op ? IBV_WC_RDMA_READ : IBV_WC_RDMA_WRITE,
                          .vendor_err = 23};
    signaled = 0;
    return 1;
}
int main(void) {
    struct ibv_context ctx = {.ops = {.post_send = send_chain, .poll_cq = poll_one}};
    struct ibv_cq cq = {.context = &ctx};
    struct ibv_qp qp = {.context = &ctx};
    struct queue q = {.cq = &cq, .qp = &qp};
    struct piece pieces[64];
    for (unsigned i = 0; i < 64; ++i)
        pieces[i] = (struct piece){4096 * (i + 1), 8192 * (i + 1), 4096, 32, 64};
    assert(kr_post(&q, 0, pieces, 65, 1) == EINVAL);
    int is_read;
    uint64_t token;
    unsigned status, vendor;
    for (read_op = 0; read_op <= 1; ++read_op) {
        count = 0;
        fail_at = 7;
        assert(kr_post(&q, read_op, pieces, 64, 999) == ENOMEM);
        assert(count == 7 && !signaled);
        count = 0;
        fail_at = -1;
        assert(!kr_post(&q, read_op, pieces, 64, 999));
        assert(count == 64);
        assert(kr_poll(&q, &token, &status, &vendor, &is_read) == 1);
        assert(is_read == -1 && token == 999 && status == IBV_WC_REM_ACCESS_ERR && vendor == 23);
        assert(!kr_poll(&q, &token, &status, &vendor, &is_read));
    }
    completion_status = IBV_WC_SUCCESS;
    int ops[] = {0, 0, 1, 1, 0};
    int fences[] = {1, 0, 0, 0, 1};
    for (unsigned i = 0; i < sizeof(ops) / sizeof(ops[0]); ++i) {
        count = 0;
        read_op = ops[i];
        leading_fence = fences[i];
        assert(!kr_post(&q, read_op, pieces, 64, 999));
        assert(kr_poll(&q, &token, &status, &vendor, &is_read) == 1);
        assert(status == 0 && is_read == read_op);
    }
    struct queue *closing = malloc(sizeof(*closing));
    *closing = q;
    assert(kr_destroy(closing) == EBUSY && !cq_drops);
    assert(kr_destroy(closing) == EBUSY && cq_drops == 1);
    assert(kr_destroy(closing) == 0 && cq_drops == 2 && qp_drops == 2);
    return 0;
}
