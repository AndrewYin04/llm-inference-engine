#pragma once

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

    std::optional<T> pop()
    {
        std::unique_lock lock(mutex);
        readable.wait(lock, [this] {
            return closed || !values.empty();
        });
        if (values.empty()) {
            return std::nullopt;
        }
        T value = std::move(values.front());
        values.pop();
        lock.unlock();
        writable.notify_one();
        return value;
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
    const std::size_t capacity;
    std::queue<T> values;
    std::mutex mutex;
    std::condition_variable readable;
    std::condition_variable writable;
    bool closed = false;
};

}
