#include "../graph_timer/graph_timer.hpp"

#include <functional>
#include <stdexcept>
#include <string>

#include <musa_runtime_api.h>

namespace deepinfer::graph_timer {

static void check_musa(musaError_t rc, const char *op) {
    if (rc != musaSuccess) {
        (void)musaGetLastError();
        throw std::runtime_error(
            std::string(op) + " failed: " + musaGetErrorString(rc) + " (rc=" + std::to_string(static_cast<int>(rc)) + ")");
    }
}

bool supported() { return false; }

EventHandle::EventHandle() {
    musaEvent_t event = nullptr;
    check_musa(musaEventCreate(&event), "musaEventCreate");
    raw_event_ = reinterpret_cast<int64_t>(event);
}

EventHandle::EventHandle(int64_t raw_event) : raw_event_(raw_event) {}

void EventHandle::record(int64_t stream, bool capture_external) const {
    if (raw_event_ == 0) {
        throw std::runtime_error("EventHandle::record called on null MUSA event");
    }
    if (capture_external) {
        throw std::runtime_error(
            "MUSA graph capture-external event recording is unsupported (PRB-07); time outer replay with capture_external=False");
    }
    check_musa(musaEventRecord(reinterpret_cast<musaEvent_t>(raw_event_), reinterpret_cast<musaStream_t>(stream)), "musaEventRecord");
}

void EventHandle::synchronize() const {
    if (raw_event_ == 0) {
        throw std::runtime_error("EventHandle::synchronize called on null MUSA event");
    }
    check_musa(musaEventSynchronize(reinterpret_cast<musaEvent_t>(raw_event_)), "musaEventSynchronize");
}

bool EventHandle::query() const {
    if (raw_event_ == 0) {
        throw std::runtime_error("EventHandle::query called on null MUSA event");
    }
    musaError_t res = musaEventQuery(reinterpret_cast<musaEvent_t>(raw_event_));
    if (res == musaErrorNotReady) {
        (void)musaGetLastError();
        return false;
    }
    check_musa(res, "musaEventQuery");
    return true;
}

float EventHandle::elapsed_time(const EventHandle &end_event) const {
    if (raw_event_ == 0 || end_event.raw_event_ == 0) {
        throw std::runtime_error("EventHandle::elapsed_time called on null MUSA event");
    }
    float ms = 0.0f;
    musaError_t rc = musaEventElapsedTime(
        &ms, reinterpret_cast<musaEvent_t>(raw_event_), reinterpret_cast<musaEvent_t>(end_event.raw_event_));
    if (rc == musaErrorInvalidResourceHandle) {
        (void)musaGetLastError();
        throw std::runtime_error(
            "musaEventElapsedTime returned invalid resource handle (events recorded inside MUSA graph capture or unrecorded are unsupported)");
    }
    check_musa(rc, "musaEventElapsedTime");
    return ms;
}

bool EventHandle::operator==(const EventHandle &other) const { return raw_event_ == other.raw_event_; }

std::size_t EventHandle::hash() const { return std::hash<int64_t>{}(raw_event_); }

EventRecordNodeHandle::EventRecordNodeHandle(int64_t raw_node, int64_t raw_graph_exec)
    : raw_node_(raw_node), raw_graph_exec_(raw_graph_exec) {}

EventHandle EventRecordNodeHandle::get_event() const {
    throw std::runtime_error("MUSA MUSAGraph does not expose raw graph nodes (EventRecordNodeHandle::get_event unsupported)");
}

void EventRecordNodeHandle::set_event(const EventHandle & /*event*/) {
    throw std::runtime_error("MUSA MUSAGraph does not expose raw graph exec (EventRecordNodeHandle::set_event unsupported)");
}

GraphHandle::GraphHandle(py::object graph) : graph_(std::move(graph)) {
    if (py::hasattr(graph_, "raw_musa_graph") && py::hasattr(graph_, "raw_musa_graph_exec")) {
        raw_graph_ = graph_.attr("raw_musa_graph")().cast<int64_t>();
        raw_graph_exec_ = graph_.attr("raw_musa_graph_exec")().cast<int64_t>();
    }
}

std::vector<EventRecordNodeHandle> GraphHandle::get_event_record_nodes() const {
    if (raw_graph_ == 0 || raw_graph_exec_ == 0) {
        return {};
    }
    return {};
}

bool GraphHandle::operator==(const GraphHandle &other) const {
    if (raw_graph_exec_ != 0 && other.raw_graph_exec_ != 0) {
        return raw_graph_exec_ == other.raw_graph_exec_;
    }
    return graph_.ptr() == other.graph_.ptr();
}

std::size_t GraphHandle::hash() const {
    if (raw_graph_exec_ != 0) {
        return std::hash<int64_t>{}(raw_graph_exec_);
    }
    return std::hash<PyObject *>{}(graph_.ptr());
}

} // namespace deepinfer::graph_timer
