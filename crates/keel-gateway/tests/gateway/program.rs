use super::*;
use keel_engine_protocol::{
    ConstraintActivation, ConstraintFormat, StdConstraint, generation::GenerationOptions,
};
use keel_gateway::{GenerationPipeline, GenerationRoute};
use keel_router::wire::{
    CLAIM_GATEWAY, REGISTERED_REQUEST, REQUEST_BLOCK_BITS, SUBMIT_JOB, SubmitJobReply,
};
use std::sync::mpsc as channel;
use std::task::{Context, Poll, Waker};

const WORKER_TRACE: u128 = u128::MAX - 17;

struct ProgramHandler {
    released: channel::Sender<(ReqId, u128)>,
    published: Option<channel::Sender<channel::Sender<()>>>,
}

impl PreprocessHandler for ProgramHandler {
    fn preprocess(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        let compiled = input.body[0] != 0;
        let stream = input.body[1] != 0;
        let mut outcome = DummyPreprocessHandler.preprocess(input, stash, worker_proc)?;
        let PreprocessOutcome::Job(job) = &mut outcome else {
            unreachable!()
        };
        job.stream = stream;
        job.trace_id = WORKER_TRACE;
        job.engine_extra = GenerationOptions {
            compiled: compiled.then(|| vec![1, 2, 3]),
            constraint: Some(StdConstraint {
                format: ConstraintFormat::Regex,
                activation: ConstraintActivation::Immediate,
                payload: "x+".into(),
                trigger_token_ids: vec![],
                bound_token_id: None,
                fallback: None,
                digest: [1; 16],
            }),
            ..Default::default()
        }
        .encode()
        .unwrap()
        .into();
        if let Some(published) = &self.published {
            let (tx, rx) = channel::channel();
            published.send(tx).unwrap();
            rx.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        Ok(outcome)
    }

    fn release_program(&self, id: ReqId, trace: u128) {
        self.released.send((id, trace)).unwrap();
    }

    fn decode_media(
        &self,
        _: [u8; 16],
        _: &[u8],
        _: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        unreachable!()
    }
}

fn worker(link: &Link, handler: ProgramHandler) -> PreprocessWorker<ProgramHandler> {
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let lane = pool.lane("request").unwrap();
    PreprocessWorker::new(
        link.name().into(),
        link.endpoint("pp", Default::default()).unwrap(),
        pool,
        lane,
        Arc::new(handler),
        Arc::new(MediaStash::new(1024)),
    )
}

#[test]
fn compiled_program_lives_until_the_terminal_response_or_cancellation() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Case {
        LocalCompile,
        Reject,
        Buffered,
        Stream,
        Disconnect,
        CancelDuringSubmit,
        FailedSubmit,
    }
    for case in [
        Case::LocalCompile,
        Case::Reject,
        Case::Buffered,
        Case::Stream,
        Case::Disconnect,
        Case::CancelDuringSubmit,
        Case::FailedSubmit,
    ] {
        let link = Link::new(LinkConfig {
            name: "lease".into(),
            force_encode: true,
            ..Default::default()
        })
        .unwrap();
        let (released, rx) = channel::channel();
        let mut worker = worker(
            &link,
            ProgramHandler {
                released,
                published: None,
            },
        );
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let gateway = link.endpoint("gateway", Default::default()).unwrap();
        let addr = gateway.addr();
        let (mux, mut source) = ResponseStreamMux::new(link.clone(), gateway);
        let pipeline = GenerationPipeline::from_router(
            Arc::new(ReqIdGenerator::new(0)),
            RouterBridge::new(mux, router.addr(), Duration::from_secs(3)),
        )
        .with_fixed_worker(WorkerTarget {
            proc_name: link.name().into(),
            ep_name: "pp".into(),
        });
        let request = HttpApiRequest {
            surface: Surface::Chat,
            context: Default::default(),
            headers: vec![],
            body: vec![
                u8::from(case != Case::LocalCompile),
                u8::from(matches!(case, Case::Stream | Case::Disconnect)),
            ],
        };
        let route = GenerationRoute {
            model_hint: None,
            has_media_hint: false,
            affinity_key: None,
            tier: TierId::new("default"),
            priority: 0,
            tenant: vec![],
            billing: Default::default(),
        };
        let mut dispatch = Box::pin(pipeline.dispatch(request, route));
        let mut cx = Context::from_waker(Waker::noop());
        let deadline = Instant::now() + Duration::from_secs(3);
        let (job, submit) = loop {
            assert!(Instant::now() < deadline);
            source.poll();
            worker.poll();
            assert!(dispatch.as_mut().poll(&mut cx).is_pending());
            if let Some(Incoming::Request(r)) = router.poll() {
                if r.method() == CLAIM_GATEWAY.id() {
                    let (_, grant) = r.take(&CLAIM_GATEWAY).unwrap();
                    grant
                        .reply(Ok(REGISTERED_REQUEST >> REQUEST_BLOCK_BITS))
                        .unwrap();
                } else {
                    break r.take(&SUBMIT_JOB).unwrap();
                }
            }
            std::thread::yield_now();
        };
        assert!(rx.try_recv().is_err());
        let req_id = job.req_id;
        if case == Case::FailedSubmit {
            drop(submit);
            source.poll();
            assert!(matches!(
                dispatch.as_mut().poll(&mut cx),
                Poll::Ready(GatewayResponse::Immediate { status: 400.., .. })
            ));
        } else if case != Case::CancelDuringSubmit {
            let accepted = case != Case::Reject;
            submit
                .reply(SubmitJobReply {
                    req_id,
                    accepted,
                    queue_depth: 0,
                    reject_error: None,
                })
                .unwrap();
            source.poll();
            if accepted {
                assert!(dispatch.as_mut().poll(&mut cx).is_pending());
                let mut output = router
                    .open_stream(
                        addr,
                        &RESPONSE_STREAM,
                        ResponseHead {
                            req_id,
                            status_code: 200,
                            is_stream: job.stream,
                            content_type: if job.stream {
                                "text/event-stream"
                            } else {
                                "application/json"
                            }
                            .into(),
                        },
                        Default::default(),
                    )
                    .unwrap();
                output
                    .send(EncodedChunk {
                        output_tokens: None,
                        generated_tokens: 0,
                        failed: false,
                        seq: 1,
                        payload: b"{}".to_vec(),
                        is_final: case != Case::Disconnect,
                    })
                    .unwrap();
                if case != Case::Disconnect {
                    output.end().unwrap();
                }
                source.poll();
                let Poll::Ready(response) = dispatch.as_mut().poll(&mut cx) else {
                    panic!("missing delivery")
                };
                if job.stream {
                    let GatewayResponse::Stream { cancel_guard, .. } = response else {
                        panic!("missing stream")
                    };
                    worker.poll();
                    assert!(rx.try_recv().is_err());
                    if case == Case::Stream {
                        cancel_guard.disarm();
                        cancel_guard.cancel_now();
                    }
                } else {
                    assert!(matches!(
                        response,
                        GatewayResponse::Immediate { status: 200, .. }
                    ));
                }
            } else {
                assert!(matches!(
                    dispatch.as_mut().poll(&mut cx),
                    Poll::Ready(GatewayResponse::Immediate { status: 400.., .. })
                ));
            }
        }
        drop(dispatch);
        worker.poll();
        if case != Case::LocalCompile {
            assert_eq!(rx.try_recv().unwrap(), (req_id, WORKER_TRACE));
        }
        assert!(rx.try_recv().is_err());
    }
}

#[test]
fn cancelled_rpc_retires_the_program_even_if_publication_wins_the_race() {
    let link = Link::new(LinkConfig {
        name: "lease-cancel".into(),
        ..Default::default()
    })
    .unwrap();
    let (released, rx) = channel::channel();
    let (published, start) = channel::channel();
    let mut worker = worker(
        &link,
        ProgramHandler {
            released,
            published: Some(published),
        },
    );
    let gateway = link.endpoint("gateway", Default::default()).unwrap();
    let req_id = ReqId(7);
    let input = PreprocessInput {
        trace_id: 10,
        key_hints: Default::default(),
        req_id,
        surface: Surface::Chat,
        headers: vec![],
        body: vec![1, 0],
        tier: TierId::new("default"),
        priority: 0,
        tenant: vec![],
        billing: Default::default(),
        ingress: IngressReturn {
            proc_name: link.name().into(),
            ep_id: gateway.id().0,
            link_addr: None,
        },
    };
    let call = gateway
        .call(
            worker.endpoint().addr(),
            &RUN_PREPROCESS,
            input,
            Default::default(),
        )
        .unwrap();
    worker.poll();
    let finish = start.recv_timeout(Duration::from_secs(3)).unwrap();
    gateway.cancel(call);
    worker.poll();
    finish.send(()).unwrap();
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        (req_id, WORKER_TRACE)
    );
    assert!(rx.try_recv().is_err());
}
