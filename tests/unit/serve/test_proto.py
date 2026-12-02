# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ``monai.deploy.serve.proto`` canonical gRPC stubs."""

from __future__ import annotations

from monai.deploy.serve.proto import map_service_pb2, map_service_pb2_grpc


def test_health_response_roundtrip():
    msg = map_service_pb2.HealthResponse(
        status="IDLE",
        models=[
            map_service_pb2.ModelInfo(
                config="3d_fullres",
                trainer="nnUNetTrainer",
                folds=5,
                patch_size=[128, 128, 128],
            )
        ],
        queue_depth=1,
        queue_capacity=4,
        in_flight_study_uid="STUDY-001",
    )
    decoded = map_service_pb2.HealthResponse.FromString(msg.SerializeToString())
    assert decoded.status == "IDLE"
    assert len(decoded.models) == 1
    assert list(decoded.models[0].patch_size) == [128, 128, 128]
    assert decoded.queue_depth == 1
    assert decoded.queue_capacity == 4
    assert decoded.in_flight_study_uid == "STUDY-001"


def test_study_request_and_response_roundtrip():
    req = map_service_pb2.StudyRequest(
        study_uid="1.2.840.113619.2.1",
        input_path="/payloads/in/s1",
        output_path="/payloads/out/s1",
    )
    dec_req = map_service_pb2.StudyRequest.FromString(req.SerializeToString())
    assert dec_req.study_uid == req.study_uid
    assert dec_req.input_path == req.input_path
    assert dec_req.output_path == req.output_path

    resp = map_service_pb2.StudyResponse(
        status="OK",
        latency_ms=1234.5,
        stages=[
            map_service_pb2.StageTiming(stage="preprocess", duration_ms=120.0),
            map_service_pb2.StageTiming(stage="write_seg", duration_ms=45.2),
        ],
    )
    dec_resp = map_service_pb2.StudyResponse.FromString(resp.SerializeToString())
    assert dec_resp.status == "OK"
    assert dec_resp.latency_ms == 1234.5
    assert [(s.stage, s.duration_ms) for s in dec_resp.stages] == [
        ("preprocess", 120.0),
        ("write_seg", 45.2),
    ]


def test_grpc_servicer_and_stub_symbols_present():
    assert hasattr(map_service_pb2_grpc, "MapServiceStub")
    assert hasattr(map_service_pb2_grpc, "MapServiceServicer")
    assert hasattr(map_service_pb2_grpc, "add_MapServiceServicer_to_server")
