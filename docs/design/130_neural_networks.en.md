<!-- translated-from: 130_neural_networks.jp.md blob:40b71661f190e60df41a58cac8e570460196284f date:2026-12-28 progress:done -->
# Neural Networks

> Primary perspective: function (Networks and modules, with internal processing stages in chronological order)

## 1. Introduction

### 1.1 Purpose

This document explains ANET's neural network infrastructure, which constructs Networks from configuration and passes TensorDicts through Network Bodies and Heads.
It connects module layout, construction-time validation, forward execution, clone/sync, and visualization boundaries into one view.

### 1.2 Audience

- Developers adding or modifying Network structures and modules
- Developers checking boundaries between Agent-specific Heads and shared Backbones
- Reviewers of shapes, dtypes, devices, initialization, and performance

### 1.3 Scope

This document covers current `NetworkConfig`, `NetworkBuilder`, Body/Branch/Block/Module, Heads, forward execution, and visualization.
See [Agents and Learning](110_agents_and_learning.en.md) for shared Agent ownership and [DQN Agents](200_dqn_agents.en.md) for DQN-specific losses and Network structures.

## 2. Basic Concepts and External Contracts

### 2.1 TensorDict and TensorSpec

Network inputs and outputs use `TensorDict`, a map from string keys to Tensors.
`TensorSpecMap` specifies each input key's shape, dtype, and value range. It starts with Observation specs inherited from EnvSpec; Agent-owned additional input specs can be added to the same map before Network construction. For DefaultDQN IQN, Agent adds `taus`, which is not an Env Observation, and Actor/Learner injects it into a copy of the input TensorDict immediately before forward.

Agent selects the specs used as inputs to its Network. For ImageClsAgent, `vector` carries the training labels consumed by Learner, so it is excluded from the Network input specs; the image `grid` is the NN input. The Env Observation and training labels are preserved.

At the Network Body entrance, `NetworkBoundaryPreprocessor`:

- Checks required input keys and their specs.
- Validates shapes including the batch dimension.
- Converts inputs not marked raw into Network input format.
- Builds the forward TensorDict without modifying the original Observation.

### 2.2 Frame-Stack Input Axis Contract

The producer of each observation declares the scale and stack-axis attributes of its spec. See [Forwarder and Perception](135_forwarder_and_perception.en.md#22-observation-specs).

`DefaultDQNAgent` uses the visualization Forwarder's output specs as Network inputs and checks action selection and Sample against them at construction. Keys obtained from ranges have a leading stack axis even for one observation or one `prev_action`, with `stack_axis` set to true. The dummy input at construction, Actor and Learner add a batch dimension to give `[B, S, *original_shape]`.

Network configurations explicitly select the following modules for their intended use rather than implicitly restoring a stack axis.

| Input and use | Module structure | Network shape |
|---|---|---|
| Vector stack into MLP | `Flatten` | `[B,S,F]` to `[B,S*F]` |
| Continuous Grid stack into Conv2d | `StackMerge` | `[B,S,C,H,W]` to `[B,S*C,H,W]` |
| Vector stack into temporal Conv1d | `Permute(0,2,1)` followed by `Conv1d` | `[B,S,F]` to `[B,F,S]` |

`Reshape` is available for general shape transformations but is not required to restore the stack-axis contract.

`StackMerge` accepts `[B, S, C, H, W]`. `NetworkBoundaryPreprocessor`, which formats discrete Grids, reads `stack_axis` from the spec and merges one-hot classes and the stack into channels. Branches on this path receive `[B, S*C, H, W]`. Continuous Grids and Grids with formatting disabled retain the stack axis.

If an input with a stack axis reaches a branch whose first module does not declare that it handles the axis, construction emits a WARN with the branch, module, key, and shape. `Flatten`, `StackMerge`, `Permute`, `Reshape`, and the two DropMerge Embedders handle the stack axis.

The Network input converts discrete values to one-hot vectors. If the minimum of `min_values` is −1, entries of −1 become all zeros. If the lower bound is omitted or nonnegative, class indices are encoded directly. The only permitted negative lower bound is −1. For a discrete Vector with one `prev_action`, for example, `[B, 1]` becomes `[B, num_classes]`. With four, the result has shape `[B, 4, num_classes]`.

To look up a table directly with integers, pass `ids(raw)` to `Embedding`. The input has rank 2 or 3. The output keeps axes of length 1 and appends an axis of size `embed.dim`, which is required. The output is float32. At positions holding −1, both the output and the gradient to the table are zero. Weights are initialized with the same `init.*` settings as a bias-free Linear, then transposed. Checkpoints from an existing Linear cannot be loaded as is.

The number of table rows is determined automatically when the block comes first, every bind term refers directly to a discrete input without a product, and all inputs have the same class count. Otherwise, `embed.num_classes` is required. The dimension and row count are positive integers. The row count may equal or exceed the largest declared class count, but the largest valid index remains that class count − 1. The lower bound is −1 if any key allows −1, and 0 otherwise. If the declarations cannot be determined, indices from −1 to the row count − 1 are allowed. The range is checked on every call on the CPU, and on CUDA when assertions are enabled. In Release builds on CUDA, a lookup outside the table can trigger a device-side assert. Restart and reproduce it on the CPU or in a Debug build to identify the block and index.

### 2.3 Body and Head

- Network Body executes the configured branch DAG and produces a feature TensorDict.
- Network Head converts features into Agent-specific outputs, such as DQN Q values, quantiles, ImageCls class logits, or PPO policy logits and values.
- To obtain several outputs from one Network, use `CompositeHeadFactory` to combine Heads. Each child Head selects its Body output keys. See [Head composition](115_on_policy_learning.en.md#4-head-composition).
- `Network` combines Body and Head and exposes one `Forward(TensorDict)`.

`Network::Forward` and prepared executors return the Head output together with the public features from `net.body.output`. Head output keys take precedence; Body Tensors are shallowly added only for keys not already present. Added features retain the Body dtype and gradient connection, independently of the FP32 conversion used when passing features to the Head. Precision of existing `q`, `q_dist`, and logits is unchanged. Callers detach features when passing them to a separate learning path.

This separation allows multiple Agent-specific Heads to use a shared Backbone.

NetworkForwardConfig is an immutable container for copies of a key and the selected ConfigData. It contains no concrete configuration types, interpretation, or validation. Network::CreateForwardExecutor(config, clock_kind, seed) delegates preparation to the Modules and Head after construction. Ordinary components are called directly. Only concrete components that use the settings return executors with private parsed enums and numeric values. Preparation propagates to child Modules. The existing computation is shared for bind, dependency closure, trace, capture, and FP32 protection. Adding a setting affects only the concrete components that use it.

CreateForwardExecutor requires a Network owned by shared_ptr.

Public nn.hpp contains NN consumer contracts. Head types, executors, GraphViz information, and weight initialization live in the public `anet/nn_head.hpp`. Body assembly and standard module registration live in `nn_impl.hpp`. Module/Head CreateExecutor returns nullptr when no dedicated executor is needed, keeping the ordinary body as the direct call target. The public header retains only the forward declarations required by signatures. The Forward execution state is referenced through forward declarations, and a cpp-local RunForward shares the Body/Head computation for default and prepared paths.

NetworkForwardExecutor keeps the Network alive. CreateForwardExecutor uses the named configuration and clock kind to prepare components. The executor holds the prepared calls and internal State for each Network. With the default configuration, it prepares no components, holds no State or clock kind, and ignores clock_kind and seed. It references the existing Module's weights. Clones require separate preparation. The configuration stays fixed during execution.

Immutable NetworkForwardCallInfo contains clock value, episode_start, and row mapping. Construct it in a separate statement before Forward(input, info). WithRowMapping copies all Params and replaces only the mapping. Internal Context holds a State pointer and a const CallInfo reference, without clock kind. Impl-local MakeContext performs no Tensor copies, draws, State updates, or computation. The reference lives only during synchronous Forward; Tensor storage must not change during the call.

Default Network::Forward(input) and ForwardUpTo(input, branch_key) pass NetworkForwardContext::GetDefault internally; Noisy defaults to μ-only. Dummy calls, extra diagnostics, other Agents, and unchanged TensorDictFunction operations use this route. Named settings are no longer passed in Context. Setting access uses no RTTI, dynamic_cast, or type tokens; internal State type management remains separate. Configuration loading validates references; consuming concrete preparation validates contents and usage, and computations validate runtime shape/device and clocks. ValidateForwardReuse delegates reuse constraints.

### 2.4 Configuration Syntax

Setting `net.branch.[items].token_mask_key = ids` builds a token mask from a `[B,N]` tensor, either an input before formatting or the output of a preceding branch. For integers, every value except −1 is active. For bool, true is active. A discrete input read only by a mask is not expanded to one-hot. `net.block.[TransEnc].token_mask_key` replaces the mask for that block's calls only, wherever the block is used. If both are omitted, there is no mask. A block setting takes effect even without a branch setting.

`NetworkConfig` primarily resolves:

- `net.block.[name].type`: reusable block definitions
- `net.body.[name].structure`: serial structures connecting blocks with `>`
- Branch bind terms, `bind_concat_dim`, raw keys, and output keys
- Per-block/per-branch config profiles

A block appearing in a structure is checked against a closed schema after its module factory finishes reading. Construction stops if the block contains an unread config key. The diagnostic reports the full key that supplied the type, the type itself, the full key and value of each unread field, and the keys the factory reads. When shared and Agent settings are merged, each field uses the full key from the source that supplied its value. Writing `out_channels` instead of `conv.out_channels` fails whether assigned with `?=` or `=`. Prior reads by copies or another reader do not bypass this validation.

Blocks absent from structures are not instantiated or schema-validated during a Run. Replacing only an existing block's type leaves fields for its old type, which stop construction as unread keys when used. Define a separately named block and select it in the structure instead.

Config profiles also validate types, numbers, required fields, and unread keys only when referenced. Construction information retains raw settings with their sources, and ToJson records string values as it does for other raw settings; dumping does not parse or mark unreferenced invalid values as read. Unreferenced global profiles are inventory, while profiles unused within their owning branch remain in the Run's unread list. Original keys overridden by local definitions count as consumed.

`bind` accepts terms separated by `,`. Within each term, it takes the feature-last elementwise product of the factors separated by `*`. The `*` operator takes precedence over `,`. Ranks are aligned by inserting singleton dimensions immediately after the lower-rank factor's batch axis. The branch's `bind_concat_dim` (default 1, negative values allowed) specifies the concatenation axis for multiple terms. Each term must have rank 2 or higher with both batch and feature axes. The axis is normalized to the maximum rank. Concatenation along batch dimension 0 is prohibited. For concatenation along the last feature axis, missing singleton axes are inserted after the lower-rank term's batch axis. Only the intermediate axes are broadcast. For example, concatenating [B,K,F] and [B,A] along axis -1 gives [B,K,F+A]. Existing axes and the batch axis are never expanded.

The current configuration JSON and `ToJson()` schema uses `bind_terms` and `bind_concat_dim`; old `bind_keys` is outside the current contract.

```properties
net.branch.[fusion].bind = main_feature * tau_embedding
net.branch.[merged].bind = fusion, context
net.branch.[merged].bind_concat_dim = -1
```

`(raw)` may be written on a factor, but its meaning is key-global. Referencing the same key from another branch still treats it as raw throughout the Network. A structure is a serial notation that chains block names with `>` and can express block repetition (`(*N)`). Merges (product and concatenation) are written with branch `bind`. See [apps/runner/config/nn.txt](../../apps/runner/config/nn.txt) and individual Run configurations for examples.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `NetworkConfig` | Immutable construction information containing block catalog, branches, output keys, and config profiles |
| `NetworkBuilder` | Entry point constructing a complete Network from Config, input specs, HeadFactory, and device |
| `NetworkBodyBuilder` | Analyzes and validates branch dependencies and builds a Body with a fixed execution order |
| `NetworkBody` | Formats inputs and executes branches sequentially to produce a feature TensorDict |
| `NetworkBranch` | DAG node that multiplies bind factors, concatenates terms, feeds one NetworkStruct, and registers the result |
| `NetworkStruct` | Executes an ordered sequence of NetworkBlocks |
| `NetworkBlock` | Combines a name and one NetworkModule |
| `NetworkModule` | Polymorphic NN module taking and returning a Tensor |
| `NetworkModuleRepository` | Process registry that resolves a type name to a NetworkModuleFactory |
| `NetworkHeadFactory` | Builds an Agent-specific Head from dummy features. `CanUseNoisyBody()` defaults to true. If it returns false, as it does for the state value network, NetworkBuilder checks the Body for Noisy layers and stops construction if it finds any, before creating the Head. |
| `NetworkHead` | Converts Body features into Agent-specific outputs |
| `CompositeHeadFactory` | Combines several Heads into one from their names, input keys, and factories |
| `Network` | Owns Body and Head and exposes forward, clone, hard/soft copy, and GraphViz |
| `NetworkForwardExecutor` | Public executor retaining the Network lifetime and purpose-specific prepared calls |
| `NetworkModuleExecutor` / `NetworkHeadExecutor` | Internal execution interfaces for Module/Head authors; CreateExecutor returns a dedicated executor or leaves the body as the direct target |

## 4. Code Map

| Area | Main files |
|---|---|
| Public consumer Config, CallInfo, Network, Executor, diagnostics, Builder | [nn.hpp](../../src/core/base/include/anet/nn.hpp) |
| Module/Head author interfaces, Body/Branch/Block/Repository | [nn_impl.hpp](../../src/core/base/src/nn_impl.hpp), [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) |
| Module implementations and registration | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) |
| Agent Heads | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp), [nn_head.cpp](../../src/core/base/src/nn_head.cpp) |
| DQN Heads | [dqn_heads.hpp](../../src/algo/dqn/src/dqn_heads.hpp), [dqn_heads.cpp](../../src/algo/dqn/src/dqn_heads.cpp) |
| Shared TensorDict operations | [common.hpp](../../src/core/base/include/anet/common.hpp), [common.cpp](../../src/core/base/src/common.cpp) |
| Tensor utilities | [tensor_util.hpp](../../src/core/base/include/anet/tensor_util.hpp), [tensor_check.hpp](../../src/core/base/include/anet/tensor_check.hpp) |
| Configuration examples | [nn.txt](../../apps/runner/config/nn.txt), [nn_cnx.txt](../../apps/runner/config/nn_cnx.txt) |
| Unit tests | [nn_test.cpp](../../src/core/base/src/nn_test.cpp) |

### 4.1 Registered Module Categories

`InitNN()` registers the following types in `NetworkModuleRepository` once. If the first registration fails partway through, subsequent calls also fail. Direct registration under an existing type name throws an exception and preserves the original factory.

| Category | Example types |
|---|---|
| Shape/routing | `Flatten`, `Permute`, `Reshape`, `Slice`, `StackMerge`, `Dropout` |
| Activation | `ReLU`, `GELU`, `SiLU`, `Mish`, `LeakyReLU`, `Tanh` |
| Normalization/pooling | `GroupNorm`, `LayerNorm`, `LayerNorm2d`, `BatchNorm2d`, `GAP1D` (mean over active positions when masked), `GAP2D`, `MaxPool2d` |
| Embedding | `Embedding` (integer table lookup), `CosineEmbedding`, `HybridSpatialEmbedder`, `SpatialEmbedder`, `SpatialPositionalEmbedding2D` |
| Layer | `Linear`, `Conv1d`, `Conv2d`, `ResBlock`, `CNBlock`, `TransformerEncoder` |
| Token | `ClsAppend` (prepends an active token), `ClsExtract` (zero if the first position is empty) |

Max pooling specified by output size (PyTorch's `AdaptiveMaxPool2d`) is unregistered. Atari's `AtariPool6` uses `MaxPool2d` (kernel size 2, stride 2, padding 1) in its place.

This table follows actual `InitNN()` registrations, not Config comments.

`CosineEmbedding` uses `cos.num_basis` (default 64) to transform taus `(B,K)` into the `cos(πiτ)` basis `(B,K,n)`. Subsequent projections and activations are configured by connecting existing `Linear`, `ReLU`, `SiLU`, or similar modules.

## 5. Static Structure

```mermaid
classDiagram
direction LR

class NetworkBuilder
class NetworkConfig
class Network {
  +CreateForwardExecutor(config, clock_kind, seed)
  +Forward(input, capture)
  +Clone(device)
  +CopyTo(target)
  +SoftCopyTo(target, tau)
}
class NetworkBody
class NetworkBranch
class NetworkStruct
class NetworkBlock
class NetworkModule
class NetworkModuleRepository
class NetworkHead
class NetworkHeadFactory
class NetworkForwardExecutor {
  +Forward(input, info, capture)
}
class NetworkForwardState {
  <<internal>>
}
class NetworkForwardContext {
  <<internal>>
}
class NetworkForwardCallInfo
class NetworkModuleExecutor
class NetworkHeadExecutor

NetworkForwardExecutor --> Network : lifetime
NetworkForwardExecutor o-- NetworkForwardState : named Network/purpose
NetworkForwardExecutor ..> NetworkForwardCallInfo
NetworkForwardExecutor --> NetworkModuleExecutor : fixed calls
NetworkForwardExecutor --> NetworkHeadExecutor : fixed call
NetworkModule --|> NetworkModuleExecutor
NetworkHead --|> NetworkHeadExecutor
Network ..> NetworkForwardExecutor : prepares named/default
NetworkBuilder ..> NetworkConfig
NetworkBuilder ..> NetworkModuleRepository
NetworkBuilder ..> NetworkHeadFactory
NetworkBuilder ..> Network : 構築
Network *-- NetworkBody
Network *-- NetworkHead
NetworkBody *-- NetworkBranch
NetworkBranch *-- NetworkStruct
NetworkStruct *-- NetworkBlock
NetworkBlock *-- NetworkModule
NetworkHeadFactory ..> NetworkHead : dummy featureから生成
```

Repositories manage factories, not training module instances or parameters. Actual Networks and parameters are owned as Agent-side Resources.

## 6. Processing Flows

### 6.1 Network Construction

DefaultDQN reads Head settings from the Agent-owned `head.init.*`, `head.projection.*`, and `head.use_dueling`. Skip uses `skip.head.init.*`, `skip.head.projection.*`, `skip.head.use_dueling` (bool), and `skip.network_mode`. Body wiring belongs to `net.*` and `skip.net.*`; Head settings are not mixed into NetworkConfig.

```mermaid
sequenceDiagram
    participant A as AgentFactory
    participant B as NetworkBuilder
    participant C as NetworkBodyBuilder
    participant R as NetworkModuleRepository
    participant D as NetworkBody
    participant H as NetworkHeadFactory

    A->>B: BuildNetwork(config, input_specs, head_factory, seed, device)
    B->>C: branch DAGを構築
    C->>R: block typeごとにfactoryを解決
    R-->>C: NetworkModuleFactory
    C-->>B: NetworkBody
    B->>D: dummy inputをforward
    D-->>B: dummy features
    B->>H: CreateHead(dummy_features)
    H-->>B: NetworkHead
    B-->>A: deviceへ配置したNetwork
```

Dummy forward determines optional input/output dimensions from actual Tensor shapes and validates Head input shapes during construction.

The `seed` is retained as Network construction information and reused by `Clone()`. Module-specific randomness is created lazily by purpose name from one `ModuleRandomSource` per Network. Spectral normalization uses only the `"spectral_norm"` stream and does not consume the global torch RNG used for parameter initialization. DefaultDQN, Rainbow, and ImageCls derive `"network"` from the Agent seed; MuZero derives `"network.rep"`, `"network.dyn"`, and `"network.pred"`.

### 6.2 Forward Preparation

```mermaid
sequenceDiagram
    participant C as Actor/Learner initialization
    participant N as Network
    participant M as Concrete Module/Head
    participant E as NetworkForwardExecutor
    C->>N: CreateForwardExecutor(config, clock_kind, seed)
    alt default setting
        N->>E: direct calls, own Network (no State)
    else named setting
        N->>M: CreateExecutor(config, clock_kind)
        M-->>N: private prepared execution or direct body
        N->>E: fix calls, own State and Network
    end
    E-->>C: execution
```

### 6.3 Forward

Each forward passes the mask in its call information. For each `ClsAppend`, replacement masks also gain a leading true. `TransformerEncoder` excludes empty keys in every layer. For rows with no active tokens, it sets the attention term to zero, including the projection bias, while the residual path and FFN still apply. Output values at empty query positions are not guaranteed.

#### Slice

The following example leaves the `encoded` output [B,32,64] as is and extracts positions 4–11 as [B,8,64].

```ini
net.block.[SliceItems] : type = Slice
net.block.[SliceItems] : slice.dim = 1
net.block.[SliceItems] : slice.start = 4
net.block.[SliceItems] : slice.length = 8
net.branch.[part] : bind = encoded
net.branch.[part] : structure = SliceItems
net.body : output.[portion] = part
net.body : output.[whole] = encoded
```

All three keys are required signed 64-bit integers. Axes are zero-based, and negative values count from the end. The batch axis and nonexistent axes cannot be specified. For axis length S, `0 ≤ start ≤ S` and `0 ≤ length ≤ S − start` are checked at construction and at execution. The end position is exclusive, and the axis is kept even when the length is 0 or 1. The dtype and device are preserved, and gradients are added at the original positions to those from other paths. Placing ClsExtract directly after an empty result fails construction.

`NetworkModule::GetTokenMaskHandling() const` returns a `TokenMaskRule`. A module declares either the existing `TokenMaskHandling` (undeclared by default) or, for Slice, `TokenMaskSlice{dim,start,length,description}`. `description` refers to diagnostic text containing the branch name and the full keys and specified values of the settings. The declaring `SliceModule` owns the string, which can be referenced only while that module is alive.

If a mask is present, the first two axes of [B,N,...] before slicing are checked against [B,N]. Slicing axis 1 slices the mask to the same range; slicing a feature axis leaves the mask unchanged. Slice also works on [B,N] IDs. Tokens are assumed to be on axis 1 even after Permute. The rank-3 requirement of attention, pooling, and token prepending is unchanged.

For a later `token_mask_key`, supply a mask that corresponds to the branch entrance. ClsAppend and Slice are applied to it in the order they were passed, and the replacement affects only that block. Pooling also ends this transformation history. Slice itself cannot take a replacement mask and does not count as attention or pooling that uses the mask. If the branch mask is still present, `part/token_mask` can be referenced.

#### Mask Pooling and Exposure

`GAP1D` averages only the active positions, including prepended tokens, and returns zero for rows with none. `Flatten` sets empty positions to zero. The mask ends at either of these blocks or at `ClsExtract`. Otherwise, it is exposed as bool under the branch name, as in `items/token_mask`. Later mask settings and body output mappings can refer to it, and it reaches the Head as float32 ones and zeros. The contents of empty positions stay out of the result only if the path contains no undeclared blocks, a mask reaches every attention and pooling step, and every mask marks those positions as empty.

```mermaid
sequenceDiagram
    participant C as Actor/Learner
    participant E as NetworkForwardExecutor
    participant R as internal RunForward
    participant P as BoundaryPreprocessor
    participant B as NetworkBody
    participant H as prepared Head/body
    C->>C: construct immutable CallInfo
    C->>E: Forward(input TensorDict, info)
    E->>E: MakeContext(info)
    E->>R: RunForward(body, input, context, fixed calls)
    R->>B: Forward(input, context, fixed calls)
    B->>P: Format(raw input)
    P-->>B: formatted TensorDict
    B->>B: execute branches in dependency order
    B-->>R: feature TensorDict
    R->>H: Forward(features, context)
    H-->>R: Agent TensorDict
    R-->>E: output
    E-->>C: output
```

Requesting `nn_trace/` through capture collects branch inputs and visualizable block outputs. A forward without that request does not produce them.

For ordinary DQN and QR-DQN, when the Body publishes `dueling_value` and `dueling_advantage`, the Dueling Head combines them directly in FP32. The Network outputs with the same names keep the original Body dtype. If `features` is also published, `head.use_dueling=false` switches to feature projection. See [shapes and a configuration example](200_dqn_agents.en.md#computing-v-and-a-in-the-body).

## 7. Configuration, Lifetimes, Errors, and Performance

### 7.1 Construction-Time Validation

Construction rejects mask settings that are empty, name an unknown key, form a cycle, target a block that does not read masks, or name a real-valued key. For attention, pooling, and token prepending, the first two axes of `[B,N,D]` and `[B,N]` are checked against each other. A WARN is issued when an integer input has no declared lower bound or the smallest declared lower bound is greater than −1. Blocks that do not declare how they handle masks and branch masks that nothing uses also produce a WARN. The mask still passes through undeclared blocks to later ones.

- Unregistered module types, missing blocks, unresolvable bind keys, and cyclic branches fail during construction.
- If an input-spec key is referenced by no bind factor, no `token_mask_key` of a branch or block in use, and no direct `net.body.output` mapping, warn once per key per Run. This only identifies possible omissions; it does not guarantee reachability or semantic contribution to final outputs.
- Bind products validate batch sizes across factors. Concatenating multiple terms normalizes `bind_concat_dim` using the maximum term rank and explicitly validates its range, exclusion of the batch axis, and matching term batch sizes. Other broadcast/concatenation shape mismatches are libtorch errors.
- Input-spec versus actual TensorDict shape/dtype mismatches are detected at the Network boundary.
- IQN Head validates rank 3 `(B,K,D)`; IQN Dueling Head validates matching value/advantage B/K as local input contracts during dummy forward. This does not prove that `taus` contributes semantically to the final output.
- Select the weight initialization `mode` as follows. `default` uses the layer's own initial values, and `constant` sets all elements to `constant_val`. `xavier` draws from a uniform distribution based on the input and output counts, `he` from a normal distribution based on the output count (fan-out) and `nonlinearity`, and `trunc_normal` from a normal distribution truncated to the specified range. `orthogonal` multiplies orthogonally initialized weights by the gain. `variance_scaling` draws weights from a uniform distribution with target variance `variance_scale / fan_in` and sets bias to zero. The scale defaults to `1.0`. For convolutions, `fan_in` is the number of input channels per group times the number of kernel elements.
- `variance_scaling` supports float16, bfloat16, float32, and float64 weight tensors with output and input axes. For nonempty weights, the uniform distribution's half-width must be between the smallest positive value of the element type and half its maximum value. Sampling uses the largest half-width representable by the element type that stays within the configured half-width. The element type's precision can cause the resulting variance to differ from the target. If any condition fails, initialization stops before changing parameters and reports the configured scale and the condition it could not satisfy.
- On the first forward pass, a block checks the constraints for the type and shape of each layer configured for `variance_scaling` before registration. If a check fails, the diagnostic reports the full key that supplied the value, such as `net.block.[res1].init1.variance_scale`, and later calls to the same block report the same initialization failure.
- `ConfigReader<WeightInitConfig>` records the full key of each initialization field. `ValidateWeightInitConfig` checks the mode and `nonlinearity` (`relu`, `linear`, `tanh`, or `leaky_relu`). It requires finite numbers, `trunc_std > 0`, `trunc_a < trunc_b`, and `variance_scale > 0` for every mode. `WeightInitializer` validates directly supplied settings before applying them. For a field with no read record, the diagnostic appends ` (not read from config)` to the relative key. For `orthogonal`, `manual_gain <= 0` still selects the gain automatically.
- `ValidateLinearProjectionConfig` in `nn.hpp` validates structural `noisy.enabled` and `noisy.sigma0` before Network construction. It shares bool parsing and finite nonnegative sigma validation with ordinary Linear projection construction in `nn_modules.cpp`. Callers may supply a logical key prefix for diagnostics. Explicit invalid values are rejected even when disabled. Validation creates no Network, parameters, or RNG. The consuming component still validates mode/hold/share/count for each NN execution setting during preparation.
- `weight_norm.mode` for `Linear`, `Conv1d`, `Conv2d`, `ResBlock`, `CNBlock`, and `TransformerEncoder` uses the weights unchanged with `none`. `spectral` normalizes by the estimated largest singular value, and `spectral_cap` shrinks the weights only when the absolute value of the estimated largest singular value exceeds 1. Unknown values fail fast with the key, supplied value, and allowed values.
- `spectral` rejects zero-initialized weights at construction. For residual blocks retaining zero initialization, specify something such as `init2.mode=he`, or use `spectral_cap`.
- SN in TransformerEncoder requires `tf.use_sdpa=true`.
- Config profiles expand values in block occurrence order. Invalid profile names or interpolation settings are not silently ignored.

### 7.2 Cloning and Model Synchronization

- `Clone(device)` creates a separate Network instance with the same construction information and parameters.
- `CopyTo` performs hard updates; `SoftCopyTo` performs tau-based soft updates.
- For Networks containing SN, `SoftCopyTo` validates `tau` before changing source or target, allowing only `0 <= tau <= 0.1` or `tau=1`. After lerping buffers, it restores target u/v to unit norm. Existing tau contracts for Networks without SN are unchanged.
- Concrete Agents determine Policy/Target Network update timing and ownership.
- Eval clones provide consistent snapshots at the cost of copy time and additional memory.

### 7.3 Dtype and Device

With a mask, MultiheadAttention runs in float32 outside AMP. SDPA keeps the AMP dtype. Behavior without a mask is unchanged.

- Networks are placed on the specified device after construction.
- AMP/BF16 use depends on both Actor/Learner execution contexts and module settings.
- Some modules, including BatchNorm and LayerNorm, support FP32 execution for numerical stability.
- Conversions such as `uint8` Observations to floating point belong to the BoundaryPreprocessor contract.

### 7.4 Spectral Normalization

SN applies only to module-owned weights, excluding Heads, embeddings, biases, normalization affine parameters, layerscale, and cls tokens. ResBlock handles `conv1`, `conv2`, and `downsample` independently; CNBlock handles `dwconv`, `pwconv1`, and `pwconv2`; TransformerEncoder handles each layer's Q, K, V, `out_proj`, `linear1`, and `linear2`.

u/v are named buffers initialized using the dedicated RNG, followed by 15 power iterations. SN computation uses FP32 with autocast OFF; u/v update only during forwards in train mode with GradMode enabled. Sigma is recomputed from weights on every forward without detaching weight gradients. Effective weights are `W / sigma` for `spectral` and `W / max(1, abs(sigma))` for `spectral_cap`.

`NetworkModule::GetSpectralNormEntries()` is empty by default; participating modules expose weight, mode, and u/v. Network assigns full layer names by walking branches/blocks. Parameter norms return raw L2, effective L2 replacing only SN-weight contributions with effective weights, maximum sigma separately for feature/readout, and an invalid-count device scalar. Without SN layers, effective L2 equals raw L2 and sigma is `NaN`.

### 7.5 Visualization and Performance

- `MakeGraphViz` outputs branches, per-factor dependency edges, blocks, shapes, and parameter information from construction metadata. Enabling branch configuration details also displays `bind_concat_dim`.
- `GetTensorDictFunction` and forward capture provide access to Network internals for Conv2d visualization and probes.
- Forward, attention, and major blocks are profiled; measure costs by shape/batch size when adding modules.
- Excessively fine profiling ranges introduce measurement noise; choose meaningful processing boundaries.

### 7.6 Forward Capture and Partial Forward

`Network` implements `Forwarder` from `anet/forwarder.hpp`. Calling its common `Forward` method with a `TensorDict` and an optional `ForwardCapture` produces the same output and capture as calling `Network::Forward` directly. The caller supplies the input spec at Network construction.

`Network::Forward`, `NetworkForwardExecutor::Forward`, and `Network::ForwardUpTo` accept an optional `ForwardCapture`. Callers request exact keys or prefixes ending in `/` and use `Wants`, `WantsAny`, `Add`, `Get`, `GetAll`, `Unfulfilled`, and `Reset`. Each key holds one Tensor. Writing an unrequested key or calling `Add` a second time for the same key fails fast. `Get` returns the exact-key value or an undefined Tensor if unwritten. `GetAll` returns matching prefix keys and Tensors in write order. Prefix `X/` does not match `X` itself.

There are three writers. After each branch executes, Body detaches and writes the output if its branch name was requested. Modules check requests for base keys through `NetworkForwardContext` and write diagnostics. `NetworkStruct` supplies `<branch>/<block instance name>`, appended after a module's base key, so even repetitions such as `(*2)` do not collide. Instance names use the same `<definition name>_<sequence number>` form as checkpoints. They are independent of nn_trace drawing indices. Direct module calls have no location suffix. Branch names containing `/` are rejected at construction. NetworkStruct writes requested `nn_trace/<branch>/00_Input` and `nn_trace/<branch>/<two-digit visual index>_<block>` entries in forward order. Inputs of any rank are accepted. Numbering counts only visualizable outputs. `WantsAny(prefix)` checks whether an exact or prefix request can match below that prefix before keys are built.

The public forward entry places capture in Context. Body resets results at entry while retaining requests. At exit, any unwritten exact request or prefix request without a match fails fast with the request, reached branch, written keys, and available branch names. Head receives a Context without capture. A forward without capture creates no location strings and preserves the Actor numerical path.

`Network::ForwardUpTo(input, branch_key, capture)` uses the default Context and formatted input to execute only the target branch's ancestor closure in the existing topological order, then returns that state. `ComputeDependencyClosure` centralizes closure computation. If a bind factor matches both an input-spec key and a branch name, the builder records the input as the source. The full forward pass, the partial forward pass (including dependency traversal), and the structure diagram use that source. Unknown branches fail fast with the supplied name and the list from `GetBranchNames()`.

Use `Network::ForwardOutputs(input, keys)` when only the Body's public outputs are needed, as in state value inference. List the names from `body.output.[name]` in `keys`. The method formats the input once, combines the dependencies of all requested outputs, and runs each required branch once in order. It bypasses the Head and returns only the values for the requested public names. If an input is exposed directly, the returned value includes preprocessing such as one-hot encoding. As in a regular Forward, a branch with the same name takes precedence. The method rejects names that are not public. A name that refers only to an input cannot be used as a branch name in `ForwardUpTo`, even if the input is public.

A partial forward pass also follows the branches that produce masks. TransformerEncoder uses the public constant `kTransformerEncoderAttentionEntropyCaptureKey` (`TransformerEncoder/attention_entropy`). Only when requested, it passes each layer's inputs, effective Q/K weights, and mask to `ComputeAttentionEntropy`. The computation runs with autocast disabled, NoGrad, and FP32. Let n be the number of active tokens in each sample. The entropy of the distribution, excluding empty keys, is divided by ln n. Samples with n below 2 and queries at empty positions are excluded, and the remaining queries are averaged with equal weight across heads and samples. If none remain, the value is NaN. Without a mask, n is the sequence length. The Encoder writes one FP32 Tensor with one entry per layer and does not transport probability matrices.

Plasticity statistics accept rank-2 `(N,D)` features and a requested metric set, compute only requested statistics from detached FP32 CPU features, and are cached by the caller. Steps without srank requests perform no SVD. Simultaneous requests for δ=0.01 / 0.05 / 0.20 share one `svdvals` and cumsum. Each result is optional, preventing uncomputed fields from being read as valid values. Unqualified srank means δ=0.01.

`ComputeParameterNormSplit(final_feature_branch_key)` uses the same dependency closure, grouping trainable parameters in closure branches as feature and parameters in other branches and Head as readout. It returns each group's raw L2, effective L2, and maximum sigma as FP32 device scalars. It uses neither forward nor RNG and excludes parameters whose `requires_grad` is false from norms.

### 7.7 Noisy Linear and Execution State

Body `Linear` defaults to `noisy.enabled=false`, `noisy.sigma0=0.5`, and `force_fp32=false`. Existing weight/bias remain μ with their names, initialization, and RNG order preserved. Enabling Noisy registers signed trainable `sigma_weight` / `sigma_bias`, both initialized to `sigma0 / sqrt(fan_in)`.

The concrete LinearProjectionModule composed by Body Linear and Heads privately interprets noisy.mode/hold/share/count during preparation. Consuming preparation validates written types, enums, ranges, required fields, episode/batch compatibility, and clock constraints. Unreferenced entries are not validated. Each instantiated named execution setting owns a fresh read scope and rejects unread keys after all concrete components have been prepared. Noisy OFF still validates explicit recognized values but does not require fields for an execution mode it does not use. Mu-only likewise does not require unused holding fields.

Each named execution object owns an opaque `NetworkForwardState` that stores ε per module instance and a dedicated RNG. The call mode resamples when the clock changes. The count mode resamples every N Actor calls. The episode mode resamples only for Actor lanes marked by `episode_start`. Repeating a forward at the same clock preserves ε and does not apply an episode boundary twice. Episode boundaries do not reset count. Held shape/device mismatches and backward clocks fail fast. The row_mapping is an immutable NetworkForwardRowMapping. At construction, it validates CPU int64 indices and the source-row count once, then transfers indices to the execution device once. Projections use SelectRows without exposing internal indices and check only row/device metadata at execution. GetIndices returns an independent inspection copy.

A regular repetition may reuse a validated mapping when the source row count, repetition order and count, and destination device type and index match. First check that the row count is positive and each group and the total have the expected lengths. Keep the mapping immutable and alive through its last use, and order reads after the transfer. The entry point for arbitrary indices still checks every value. The mapping holds no noise or execution state.

Concrete prepared calls own the parsed values. Inside the NN, `PreparedModuleChildren<N>` manages each child's preparation result and the fixed call target for its implementation. `PreparedHeadExecutor<Head, ForwardMethod, N>` binds the specified computation at compile time. Shared components do not interpret DQN, Noisy, or concrete settings. If all children use the default behavior, the original Head is called directly. A regular forward pass requires no configuration lookup, parsing, or configuration locks. It is independent of the source's lifetime, later changes, and other keys with the same name.

The sample mode computes `Linear(x, μ)` and `Linear(x*ε_in, σ)*ε_out` separately using factorized ε. It never materializes `[B,out,in]` weights. Broadcasting ε across non-batch axes gives every IQN τ the same ε. In μ-only mode and with `GetDefault()`, σ stays out of the computation graph and no ε or RNG state is consumed. Spectral normalization (SN) normalizes only μ within the existing FP32 boundary. The `force_fp32` setting is independent of whether Noisy is ON or OFF. It preserves normal AMP inheritance and the Head's FP32 boundary.

Cloning, hard/soft copying, and serialization include μ/σ parameters and existing buffers, but exclude ε, clocks, and RNG from caller boxes. Copying or snapshot synchronization does not trigger redraws. `GetNoisyParameterEntries()` exposes paired μ/σ, weight/bias, and branch metadata only for optimizer classification and diagnostics, never for execution-setting interpretation.

`ComputeNoisyParameterStatistics(feature_key)` classifies the feature dependency closure versus readout and returns weight/bias σ mean-abs and L2 ratios. Only paired μ contributes to denominators, using effective μ for SN. Empty populations are NaN; a zero denominator invalidates only its ratio. Existing weight norms exclude σ.

## 8. Tests and Extension Checks

Use the [RFD0211 verification resources](../../src/core/base/testdata/rfd0211/README.md) to check Network traversal, normalization, and weight copying.

See the [extension point table in the framework overview](010_framework_overview.en.md#43-extension-points) for the public extension points.

- [RFD0117 validation resources](../../src/core/base/testdata/rfd0117/README.md): closed validation of referenced blocks/profiles, handling of unreferenced definitions, and checks of the shipped configuration.

When changing Networks, check the following:

1. Test valid construction from Config and fail-fast behavior for invalid settings.
2. Ensure shapes/dtypes/devices match between dummy and real forwards.
3. Check parameters and outputs after clone, hard copy, and soft copy.
4. Verify Dropout, Normalization, and DropPath semantics in train/eval modes.
5. Check AMP/BF16 and FP32 paths through corresponding Agent tests.
6. Register new module types in `InitNN()` and match their names to configuration examples.
7. Preserve GraphViz/Trace and expose visualization support where needed.
8. When extending bind, validate parsing, dependency order, cycles, runtime shapes, ToJson, GraphViz, and unused-input warnings under the same term/factor contract.
9. Include mask references in dependency order, cycle checks, partial forward passes, unused-input warnings, and structure diagrams. JSON records `token_mask_key` only for branches and blocks that specify it.

See the [RFD0084 validation instructions](../../src/core/base/testdata/rfd0084/README.md) for execution-setting ownership and independent Module / Head extension tests.

Main unit tests are in [nn_test.cpp](../../src/core/base/src/nn_test.cpp); DQN/ImageCls tests also validate Agent integration.

- See the [RFD0170 validation assets](../../src/core/base/testdata/rfd0170/README.md) for nn_trace requests, full-value comparison, and propagation through Runner.

## 9. Related Documents

- [Framework Overview](010_framework_overview.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Common components for policy-based learning](115_on_policy_learning.en.md)
- [Observability](140_observability.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [PPO Agents](230_ppo_agents.en.md)
- [Configuration Example: nn.txt](../../apps/runner/config/nn.txt)
- [TensorDict Unification ADR](../adr/0002-tensordict-function-unify.md)
- [SDPA ADR](../adr/0004-sdpa-attention-via-aten.md)
- [Dropout Configuration ADR](../adr/0007-nn-dropout-config-semantics.md)
- [WeightInit ADR](../adr/0008-weight-init-mode-string.md)
- [IQN Bind-Product DAG ADR](../adr/0018-iqn-via-bind-product-dag.md)
- [Prepared NN Forward ADR](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)
