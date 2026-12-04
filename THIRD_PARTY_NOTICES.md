# Third-party notices

## MuScriptor (Kyutai / Mirelo)
The note engine of ATM 2.0 is MuScriptor, a transformer that transcribes music into notes and drums.

* Source: https://github.com/muscriptor/muscriptor
* Code: MIT License.
* **Model weights: Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0).** Commercial use is not allowed.
  Credit: Kyutai and Mirelo. The weights used here were converted to the GGUF format (F16) without retraining.

## muscriptor.cpp
`engine/muscriptor/` is a copy of the C++ port https://github.com/audiohacking/muscriptor.cpp (MIT License, see
`engine/muscriptor/LICENSE`) with small changes by COTERIA: cancel / progress callbacks, a function that returns the notes,
and the CPU thread count.

## ggml
https://github.com/ggml-org/ggml - MIT License. Downloaded at build time.

## pocketfft
https://github.com/mreineck/pocketfft - BSD-3-Clause License. Downloaded at build time (header only).

## JUCE
https://juce.com - dual licensed (AGPLv3 / commercial).
