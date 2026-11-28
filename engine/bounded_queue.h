#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace inference {

template <class T>
class BoundedQueue
{
public:
    explicit BoundedQueue(std::size_t capacity) : capacity(capacity)
    {
        if (capacity == 0) {
            throw std::invalid_argument("queue capacity must be positive");
        }
    }

    bool push(T value)
    {
        std::unique_lock lock(mutex);
        writable.wait(lock, [this] {
            return closed || values.size() < capacity;
        });
        if (closed) {
            return false;
        }
        values.push(std::move(value));
        lock.unlock();
        readable.notify_one();
        return true;
    }

    // Blocks until a value is available or the queue is closed and drained.
    std::optional<T> pop()
    {
        std::unique_lock lock(mutex);
        readable.wait(lock, [this] {
            return closed || !values.empty();
        });
        return take(lock);
    }

    // Returns a value only if one is already queued.
    std::optional<T> try_pop()
    {
        std::unique_lock lock(mutex);
        return take(lock);
    }

    // Like pop(), but gives up at the deadline.
    template <class Clock, class Duration>
    std::optional<T> pop_until(const std::chrono::time_point<Clock, Duration>& deadline)
    {
        std::unique_lock lock(mutex);
        readable.wait_until(lock, deadline, [this] {
            return closed || !values.empty();
        });
        return take(lock);
    }

    // True once close() was called and every queued value was taken.
    bool drained()
    {
        std::lock_guard lock(mutex);
        return closed && values.empty();
    }

    void close()
    {
        {
            std::lock_guard lock(mutex);
            closed = true;
        }
        readable.notify_all();
        writable.notify_all();
    }

private:
    std::optional<T> take(std::unique_lock<std::mutex>& lock)
    {
        if (values.empty()) {
            return std::nullopt;
        }
        T value = std::move(values.front());
        values.pop();
        lock.unlock();
        writable.notify_one();
        return value;
    }

    const std::size_t capacity;
    std::queue<T> values;
    std::mutex mutex;
    std::condition_variable readable;
    std::condition_variable writable;
    bool closed = false;
};

}
