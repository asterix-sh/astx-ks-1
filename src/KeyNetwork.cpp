#include "KeyNetwork.h"

#include <cstring>

namespace astx
{
KeyNetwork::KeyNetwork (const void* weights, size_t bytes)
{
    if (weights == nullptr || bytes != weightCount * sizeof (float))
        return;

    parameters.resize (weightCount);
    std::memcpy (parameters.data(), weights, bytes);
    stack.build (inputs, shapes, keys, parameters.data());
}
}
