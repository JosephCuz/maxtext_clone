import jax
from flax import nnx
from maxtext.layers import linears, nnx_wrappers, initializers, quantizations
from maxtext.common.common_types import Config
from jax.sharding import Mesh, NamedSharding
import jax.numpy as jnp
import numpy as np
from typing import Iterable, Optional

from maxtext.common.common_types import DType, ShardMode, Array
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.layers.initializers import NdInitializer, nd_dense_init
from maxtext.utils import max_logging, max_utils


class LearnToInitDecoderLayer(nnx.Module):
  """A generic wrapper that initializes a base decoder layer and swaps its DenseGeneral modules."""

  def __init__(
    self,
    base_layer_cls,
    config: Config,
    model_mode: str,
    mesh: Mesh,
    rngs: nnx.Rngs,
    quant=None,
    **kwargs,
  ):
    # Instantiate the original layer (e.g., LlamaDecoderLayer)
    self.learn_to_init_wrapper = base_layer_cls(
        config=config,
        model_mode=model_mode,
        mesh=mesh,
        rngs=rngs,
        quant=quant,
        **kwargs
    )

    self.config = config
    self.rngs = rngs

    self.self_attention_module_name = "self_attention"    

    # replace relevant nnx modules with customized LearnToInit modules
    self._customize_attention_modules(self.learn_to_init_wrapper)

  def _customize_attention_modules(self, module: nnx.Module):
    """Replaces specific DenseGeneral modules (q, k, v projections) in the attention module."""
    attention_module = getattr(module, self.self_attention_module_name, None)
    if attention_module is None:
      return

    # Target Q, K, V projections sub module names
    target_names = ["query", "key", "value", "out"]
    
    for name in target_names:
      child = getattr(attention_module, name, None)
      if isinstance(child, linears.DenseGeneral):        
        orig_proj_shape = child.kernel.shape
        # TODO: infer teacher_shape from configuration
        if name in ("query", "key", "value"):
          assert len(orig_proj_shape) == 3          
          # From (embed_dim, num_heads, head_dim) to (embed_dim, num_heads/2, head_dim*2)
          c_shape = orig_proj_shape
          teacher_shape = (c_shape[0], c_shape[1] * 2, c_shape[2] // 2)
        elif name == "out":
          assert len(orig_proj_shape) == 3
          # From (num_heads, head_dim, embed_dim) to (num_heads/2, head_dim*2, embed_dim)
          c_shape = orig_proj_shape
          teacher_shape = (c_shape[0] * 2, c_shape[1] // 2, c_shape[2])          
        else:
          # Should not happen with the current target_names
          continue        
        new_module = LearnToInitDense(
            in_features_shape=child.in_features_shape,  
            out_features_shape=child.out_features_shape,
            C=jnp.empty(teacher_shape),
            axis=child.axis,
            weight_dtype=child.weight_dtype,
            dtype=child.dtype,
            kernel_init=child.kernel_init,
            kernel_axes=child.kernel_axes,
            quant=child.quant,
            use_bias=child.use_bias,
            shard_mode=child.shard_mode,
            matmul_precision=child.matmul_precision,
            is_output_projection=(name == "out"),
            rngs=self.rngs, # Re-use the layer's RNG stream
        )
        # Swap the module in the mutable NNX graph
        setattr(attention_module, name, new_module)
        
        

  def __call__(self, *args, **kwargs):
    # Just forward the forward pass arguments to the base layer
    return self.learn_to_init_wrapper(*args, **kwargs)




class LearnToInitDense(nnx.Module):
  TENSOR_A_NAME = "A"
  TENSOR_B_NAME = "B"
  TENSOR_C_NAME = "C"

  def __init__(
      self,
      in_features_shape: Iterable[int] | int,
      out_features_shape: Iterable[int] | int,      
      C: Optional[jax.Array] = None,  # C is assumed to be the teacher tensor
      axis: Iterable[int] | int = -1,
      weight_dtype: DType = jnp.float32,
      is_output_projection: bool = False,
      dtype: DType = jnp.float32,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes: tuple[None | str, ...] = (),
      quant: None | Quant = None,
      use_bias: bool = False,
      shard_mode: ShardMode = ShardMode.AUTO,
      matmul_precision: str = "default",
      parameter_memory_host_offload: bool = False,
      *,  # Following arguments are keyword-only
      rngs: nnx.Rngs = None,
  ):
    self.in_features_shape = linears.canonicalize_tuple(in_features_shape)
    self.out_features_shape = linears.canonicalize_tuple(out_features_shape)
    self.axis = linears.canonicalize_tuple(axis)
    self.weight_dtype = weight_dtype
    self.is_output_projection = is_output_projection
    self.dtype = dtype
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.quant = quant
    self.use_bias = use_bias
    self.shard_mode = shard_mode
    self.matmul_precision = matmul_precision
    self.parameter_memory_host_offload = parameter_memory_host_offload
    
    self.C = nnx.Param(C, sharding=())
    if not quantizations.in_serve_mode(self.quant):
      kernel_shape = self.in_features_shape + self.out_features_shape
      assert len(kernel_shape) == 3, "LearnToInitDense currently only supports 3D kernels for attention."
      assert len(self.C.value.shape) == 3, "The teacher tensor C must be 3D."

      if self.is_output_projection:
        # For output projection: student(u,v,b_s), teacher(x,y,b_t)        
        u, v, b_s = kernel_shape
        x, y, b_t = self.C.value.shape
        assert b_s == b_t, f"Embedding dimension mismatch for output projection: {b_s} != {b_t}"        
        self.A = nnx.Param(
            nnx.initializers.lecun_normal()(rngs.params(), (x, u), self.weight_dtype),
            sharding=(None, None),
        )
        self.B = nnx.Param(
            nnx.initializers.lecun_normal()(rngs.params(), (v, y), self.weight_dtype),
            sharding=(None, None),
        )
      else:
        # For Q,K,V projections: student(b_s,u,v), teacher(b_t,x,y)
        b_s, u, v = kernel_shape
        b_t, x, y = self.C.value.shape
                
        assert b_s == b_t, f"Dimension mismatch for QKV projection: {b_s} != {b_t}"
        self.A = nnx.Param(
            nnx.initializers.lecun_normal()(rngs.params(), (x, u), self.weight_dtype),
            sharding=(None, None),
        )
        self.B = nnx.Param(
            nnx.initializers.lecun_normal()(rngs.params(), (y, v), self.weight_dtype),
            sharding=(None, None),
        )
    
    if self.use_bias:
      bias_axes = self.kernel_axes[-len(self.out_features_shape) :]
      bias_shape = self.out_features_shape
      self.bias = nnx.Param(
          initializers.default_bias_init(rngs.params(), bias_shape, self.weight_dtype),
          sharding=bias_axes,
      )
    else:
      self.bias = None

    if quant:
      dot_general_cls = quant.dot_general_cls(mesh_axes=kernel_axes)
      dot_general_linen = dot_general_cls()
      quant_dot_general = nnx_wrappers.ToNNX(dot_general_linen, rngs=rngs)
      self._quant_dot_general_name = f"{type(dot_general_linen).__name__}_0"
      setattr(self, self._quant_dot_general_name, quant_dot_general)
      block_size = getattr(quant, "get_block_size", lambda: 1)()  # needed for TE MXFP8
      dummy_inputs = jnp.zeros((block_size, *self.in_features_shape), dtype=self.dtype)
      self(dummy_inputs, _initializing=True)
    else:
      self._quant_dot_general_name = None

  @property
  def quant_dot_general(self) -> nnx_wrappers.ToNNX | None:
    if self._quant_dot_general_name is None:
      return None
    return getattr(self, self._quant_dot_general_name)

  def __call__(self, inputs: Array, _initializing: bool = False, out_sharding: NamedSharding | None = None) -> Array:    
    inputs = jnp.asarray(inputs, self.dtype)
    norm_axis = linears.normalize_axes(self.axis, inputs.ndim)
    
    for i, ax in enumerate(norm_axis):
      if inputs.shape[ax] != self.in_features_shape[i]:
        raise ValueError(
            f"Input dimension {inputs.shape[ax]} at axis {ax} "
            f"does not match expected input feature size {self.in_features_shape[i]}"
        )

    if self.C.value.shape[0] == 0:
        raise ValueError("The 'C' tensor in LearnToInitDense has not been initialized. "
                         "Please inject the teacher weights before training.")
    kernel = _calc_attn_weight(self.A, self.B, self.C, self.is_output_projection, self.matmul_precision)    
    if self.parameter_memory_host_offload:
      max_logging.log("linear.py: Moving parameter logits_dense kernel to device")
      kernel = jax.device_put(kernel, max_utils.device_space())
    kernel = jnp.asarray(kernel, self.dtype)

    # out_sharding should be None for auto mesh axis
    if self.shard_mode != ShardMode.EXPLICIT:
      out_sharding = None

    contract_ind = tuple(range(0, len(self.axis)))
    output = linears._compute_dot_general_nnx(
        inputs,
        kernel,
        norm_axis,
        contract_ind,
        self.matmul_precision,
        self.quant_dot_general,
        _initializing,
        out_sharding,
    )

    if self.bias is not None:
      bias = jnp.asarray(self.bias[...], self.dtype)
      output += bias
    return output

def _calc_attn_weight(A: jax.Array | nnx.Param, 
                      B: jax.Array | nnx.Param, 
                      C: jax.Array | nnx.Param, 
                      is_output_projection: bool, 
                      matmul_precision: str = "default", 
                      scan_dim: str = ""
):
  if is_output_projection:
      intermediate = jnp.einsum(f"x{scan_dim}yb,x{scan_dim}u->y{scan_dim}ub", C, A, precision=matmul_precision)
      kernel = jnp.einsum(f"y{scan_dim}ub,v{scan_dim}y->u{scan_dim}vb", intermediate, B, precision=matmul_precision)
  else:
      intermediate = jnp.einsum(f"b{scan_dim}xy,x{scan_dim}u->b{scan_dim}uy", C, A, precision=matmul_precision)
      kernel = jnp.einsum(f"b{scan_dim}uy,y{scan_dim}v->b{scan_dim}uv", intermediate, B, precision=matmul_precision)
  return kernel

def calculate_attn_weight(
      A: jax.Array, B: jax.Array, C: jax.Array, is_output_projection: bool, matmul_precision: str = "default"
  ) -> jax.Array:
    """
    Computes the final re-architectured GQA weights from the learned A, B, and teacher C matrices.
    
    This static method is designed to be called outside of the training loop,
    typically after distillation is complete, to generate the re-architectured
    weights for a student model checkpoint.

    Args:
        A: The first learned matrix.
        B: The second learned matrix.
        C: The frozen teacher tensor.
        is_output_projection: Boolean indicating if this is for an output projection.
        matmul_precision: The precision for the matrix multiplication.

    Returns:
        The computed kernel tensor.
    """    

    # In scan mode, tensors have an extra 2-nd dimension for the layer.
    # We add 'l' to the einsum string to handle this batch dimension.
    scan_dim = "l" if C.ndim == 4 else ""
    return _calc_attn_weight(A, B, C, is_output_projection, matmul_precision, scan_dim)
            

def apply_lti_model_update(student_model, student_config):
    # works for ToNXX decoder model and layer-scan mode only
    # Collect all A, B, and C tensors from the trained student model's flat parameter graph.    
    student_params = {"/".join(map(str, path)): node for path, node in nnx.graph.iter_graph(student_model)}
    lti_layers = {} # Using a dict to group A, B, C tensors by their layer path.    
    for path_str, node in student_params.items():
      if "learn_to_init_wrapper/self_attention" in path_str and isinstance(node, nnx.Param):
        # The path looks like: 'decoder/layers_0/learn_to_init_wrapper/self_attention/query/A'
        # We group by the parent path: 'decoder/layers_0/learn_to_init_wrapper/self_attention/query'
        #breakpoint()
        parts = path_str.split('/')
        parent_path = "/".join(parts[:-1])
        tensor_name = parts[-1]

        if parent_path not in lti_layers:
          lti_layers[parent_path] = {}
        lti_layers[parent_path][tensor_name] = node

    # 2. Compute the new, final kernels for each LearnToInitDense layer.
    
    new_attn_weights = {}
    for path, params in lti_layers.items():
      if (
          LearnToInitDense.TENSOR_A_NAME in params
          and LearnToInitDense.TENSOR_B_NAME in params
          and LearnToInitDense.TENSOR_C_NAME in params
      ):
        is_output_proj = "out" in path
        max_logging.log(f"Computing final learn-to-init weight for: {path}")
        final_kernel = calculate_attn_weight(
            A=params[LearnToInitDense.TENSOR_A_NAME],
            B=params[LearnToInitDense.TENSOR_B_NAME],
            C=params[LearnToInitDense.TENSOR_C_NAME],
            is_output_projection=is_output_proj,
            matmul_precision=student_config.matmul_precision,
        )
        
        # The final student structure should remove intermediate LearnToInitDense layer.
        # The path in the standard model will not have 'learn_to_init_wrapper'.
        # e.g., 'decoder/layers_0/learn_to_init_wrapper/self_attention/query' -> 'decoder/layers_0/self_attention/query/kernel'
        standard_path = path.replace("/learn_to_init_wrapper", "") + "/kernel"
        param_C = params[LearnToInitDense.TENSOR_C_NAME]
        param_C.set_value(final_kernel)
        new_attn_weights[standard_path] = param_C

    # 3. Modify the student model state in-place.      
    # we need to remove lti mode only intermediate layer state
    lti_wrapped_node = student_model.decoder.layers['learn_to_init_wrapper']
    attn_state_dict = lti_wrapped_node['self_attention']

    # TODO: avoid hardcoded path usage
    attn_state_dict['query']["kernel"] = new_attn_weights['decoder/layers/self_attention/query/kernel']
    del attn_state_dict['query'][LearnToInitDense.TENSOR_A_NAME]
    del attn_state_dict['query'][LearnToInitDense.TENSOR_B_NAME]
    del attn_state_dict['query'][LearnToInitDense.TENSOR_C_NAME]

    # Update key
    attn_state_dict['key']["kernel"] = new_attn_weights['decoder/layers/self_attention/key/kernel']
    del attn_state_dict['key'][LearnToInitDense.TENSOR_A_NAME]
    del attn_state_dict['key'][LearnToInitDense.TENSOR_B_NAME]
    del attn_state_dict['key'][LearnToInitDense.TENSOR_C_NAME]

    # Update value
    attn_state_dict['value']["kernel"] = new_attn_weights['decoder/layers/self_attention/value/kernel']
    del attn_state_dict['value'][LearnToInitDense.TENSOR_A_NAME]
    del attn_state_dict['value'][LearnToInitDense.TENSOR_B_NAME]
    del attn_state_dict['value'][LearnToInitDense.TENSOR_C_NAME]

    # Update out
    attn_state_dict['out']["kernel"] = new_attn_weights['decoder/layers/self_attention/out/kernel']
    del attn_state_dict['out'][LearnToInitDense.TENSOR_A_NAME]
    del attn_state_dict['out'][LearnToInitDense.TENSOR_B_NAME]
    del attn_state_dict['out'][LearnToInitDense.TENSOR_C_NAME]
    
    del student_model.decoder.layers['learn_to_init_wrapper']
    student_model.decoder.layers.update(lti_wrapped_node)
