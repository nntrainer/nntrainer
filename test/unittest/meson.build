fs = import('fs')

unittest_nntrainer_deps = [
  nntrainer_test_deps,
  nntrainer_ccapi_dep
] # if unittest-wide dep is added, this is the place to add

if get_option('platform') == 'tizen'
  unittest_nntrainer_deps += [ nntrainer_capi_dep ] # so that feature_state can be overridden
endif

# test material need to be unzipped from "(project_home)/packaging/"
unzip_target = [
  ['trainset.tar.gz', ''],
  ['valset.tar.gz', ''],
  ['testset.tar.gz', ''],
  ['unittest_layers.tar.gz', 'unittest_layers'],
  ['unittest_layers_w16a16.tar.gz', 'unittest_layers'],
  ['unittest_layers_embedding.tar.gz', 'unittest_layers'],
  ['unittest_models.tar.gz', 'unittest_models'],
  ['unittest_models_v2.tar.gz', 'unittest_models'],
  ['unittest_models_v3.tar.gz', 'unittest_models'],
  ['unittest_models_multiout.tar.gz', 'unittest_models'],
  ['unittest_models_exeorder.tar.gz', 'unittest_models'],
]

src_path = meson.source_root() / 'packaging'
dest_path = nntrainer_test_resdir

foreach target: unzip_target
  _src_path = src_path / target[0]
  _dest_path = dest_path / target[1]

  if build_machine.system() == 'windows'
    _src_path_win = _src_path.replace('/', '\\')
    _dest_path_win = _dest_path.replace('/', '\\')
    if not fs.exists (_dest_path_win)
      run_command([prog_win_cmd, '/C', 'mkdir', _dest_path_win], check: true)
    endif
    run_command([prog_win_cmd, '/C', 'tar', 'xzf', _src_path_win, '-C', _dest_path_win], check: true)
  else
    run_command(['mkdir', '-p', _dest_path], check: true)
    run_command(['tar', 'xzf', _src_path, '-C', _dest_path], check: true)
  endif
endforeach

src_path_label = src_path / 'label.dat'
dest_path_label = dest_path / 'label.dat'
if build_machine.system() == 'windows'
  src_path_label_win = src_path_label.replace('/', '\\')
  dest_path_label_win = dest_path_label.replace('/', '\\')
  run_command([prog_win_cmd, '/C', 'copy', src_path_label_win, dest_path_label_win], check: true)
else
  run_command(['cp', '-l', src_path_label, dest_path_label], check: true)
endif

test_target = [
  ['unittest_nntrainer_activations', []],
  ['unittest_nntrainer_cpu_backend', []],
  ['unittest_compute_ops_dispatch', []],
  # Closed-form contract for the fused sigmoid-gated whole-ops.
  ['unittest_sigmoid_gate_ops', []],
  ['unittest_nntrainer_fallback', []],
  ['unittest_nntrainer_tensor_types', []],
  ['unittest_nntrainer_tensor_advanced', []],
  ['unittest_nntrainer_exe_order', []],
  ['unittest_nntrainer_internal', []],
  ['unittest_nntrainer_lazy_tensor', []],
  ['unittest_nntrainer_tensor', []],
  ['unittest_nntrainer_quantizer', []],
  ['unittest_util_func', []],
  ['unittest_nntrainer_models', [
    'models' / 'models_test_utils.cpp', 'models' / 'models_golden_test.cpp'
  ]],
  ['unittest_nntrainer_graph', []],
  ['unittest_base_properties', []],
  ['unittest_common_properties', []],
  ['unittest_nntrainer_tensor_pool', []],
  # ResidencyPlanner::classify() is a header-only pure function, so its
  # decision table is covered on every runner rather than only where OpenCL
  # and a device are available.
  ['unittest_residency_planner', []],
  # Manager's input-lifespan rule (resolveInputLifespans) vs. the old
  # type-name checks, and its wiring to real LayerNodes (inputLifespansFor).
  ['unittest_nntrainer_manager_lifespan', []],
  ['unittest_nntrainer_lr_scheduler', []],
  ['unittest_nntrainer_save_with_dtype', []],
  ['unittest_safetensors_quantize', []],
  ['unittest_thread_manager', []],
  #['unittest_nntrainer_task', []],
]

if host_machine.system() != 'windows'
  test_target += [['unittest_nntrainer_appcontext', []]]
  test_target += [['unittest_nntrainer_modelfile', []]]
  test_target += [['unittest_nntrainer_tensor_utils', []]]
endif

if get_option('enable-opencl')
  test_target += [['unittest_opencl_kernels_blas', []]]
  test_target += [['unittest_opencl_kernels_int4', []]]
  test_target += [['unittest_opencl_kernels_qk_k', []]]
  test_target += [['unittest_opencl_kernels_v8c', []]]
  test_target += [['unittest_attention_kernels_cl', []]]
  # The device residency plane places FP16 activations, so the test needs the
  # FP16 tensor type as well as OpenCL.
  if get_option('enable-fp16')
    test_target += [['unittest_cl_residency', []]]
  endif
  # CPU-vs-OpenCL differential for the fused sigmoid-gated whole-ops.
  test_target += [['unittest_sigmoid_gate_ops_cl', []]]
  # CPU-vs-OpenCL differential for the embedding pooling/normalize whole-ops.
  # The backend is selected by NNTR_OPS_BACKEND so the two engines are compared
  # across separate processes.
  test_target += [['unittest_embedding_pool_ops', []]]
endif

if get_option('enable-fp16')
  test_target += [['unittest_nntrainer_tensor_fp16', []]]
  test_target += [['unittest_nntrainer_tensor_pool_fp16', []]]
  # Compares nntrainer::Half against the compiler's own half type. That needs a
  # native half to compare against, which is exactly what the wrapper exists to
  # replace, so build it only where both are available -- which is every
  # GCC/clang build including -Dfp16-impl=wrapper, and not MSVC.
  if cxx.compiles('''#ifdef __ARM_FP16_FORMAT_IEEE
__fp16 f(__fp16 a, __fp16 b) { return a * b; }
#else
_Float16 f(_Float16 a, _Float16 b) { return a * b; }
#endif
int main() { return 0; }''', name: 'a native half type to compare Half against')
    test_target += [['unittest_half_fp16', []]]
  endif
endif

if get_option('enable-profile')
  if gmock_dep.version().version_compare('>=1.10.0')
    test_target += [['unittest_nntrainer_profiler', []]]
  endif
endif

if host_machine.cpu_family() == 'aarch64'
  # KleidiAI is built only with dotprod
  if 'dotprod' in arm_features
    test_target += [['unittest_nntrainer_kleidiai', []]]
  endif

  # unittest_nntrainer_ggml_arm assumes the omp ggml wrappers, which lack some
  # multi-weight entry points, and is told when it runs the bstp or mixed ones.
  #
  # The library links the ggml GEMM wrappers of the configured thread-backend
  # only. Build the test again for every other backend, without the library,
  # so each one is run: from that backend's wrapper plus the library's
  # backend-independent ggml and thread-manager sources.
  ggml_dir = meson.source_root() / 'nntrainer' / 'tensor' / 'cpu_backend' / 'ggml_interface'
  ggml_test_common_sources = []
  foreach s : ggml_interface_common_sources
    ggml_test_common_sources += ggml_dir / s
  endforeach
  foreach s : ggml_impl_interface_sources
    ggml_test_common_sources += ggml_dir / 'nntr_ggml_impl' / s
  endforeach
  foreach s : thread_manager_sources
    ggml_test_common_sources += meson.source_root() / 'nntrainer' / 'utils' / s
  endforeach
  ggml_lib_backend = {'bstp': 'bs_threadpool', 'mixed': 'mixed'}.get(get_option('thread-backend'), 'omp')
  foreach backend : ['omp', 'bs_threadpool', 'mixed']
    ggml_test_cpp_args = backend == 'omp' ? [] : ['-DGGML_ARM_TEST_MULTI_WEIGHT_ALL_LAYOUTS=1']
    if backend == ggml_lib_backend
      ggml_test_name = 'unittest_nntrainer_ggml_arm'
      ggml_test_exe = executable(
        ggml_test_name,
        'unittest_nntrainer_ggml_arm.cpp',
        cpp_args: ggml_test_cpp_args,
        dependencies: unittest_nntrainer_deps,
        install: get_option('enable-test'),
        install_dir: application_install_dir
      )
    else
      ggml_test_name = 'unittest_nntrainer_ggml_arm_' + backend
      ggml_test_exe = executable(
        ggml_test_name,
        [
          'unittest_nntrainer_ggml_arm.cpp',
          ggml_dir / 'ggml_interface_' + backend + '.cpp',
          ggml_test_common_sources,
        ],
        cpp_args: ggml_test_cpp_args,
        dependencies: [
          gtest_dep,
          dependency('threads'),
          nntrainer_dep.partial_dependency(includes: true, compile_args: true),
          nntrainer_testutil_dep.partial_dependency(includes: true),
        ],
        install: false
      )
    endif
    test(ggml_test_name, ggml_test_exe,
      args: ['--gtest_output=xml:@0@/@1@.xml'.format(meson.build_root(), ggml_test_name)],
      timeout: test_timeout,
      suite: 'unittests'
    )
  endforeach
endif

foreach target: test_target
  exe = executable(
    target[0],
    [target[0] + '.cpp'] + [target[1]],
    # below is temporary measure, we will eventually remove unittest_nntrainer_models
    include_directories: include_directories('models'),
    dependencies: unittest_nntrainer_deps,
    install: get_option('enable-test'),
    install_dir: application_install_dir
  )
  test(target[0], exe,
    args: ['--gtest_output=xml:@0@/@1@.xml'.format(meson.build_root(), target[0])],
    timeout: test_timeout,
    suite: 'unittests'
  )
endforeach

# CUDA kernel unittests (the CUDA analogue of the OpenCL kernel tests above).
# Standalone targets: the shared loop cannot add per-target dependencies, and
# these need cuda_dep (cuda_runtime.h + cudart for the managed buffers they
# compare against the host reference). They skip themselves at runtime when no
# CUDA device is present, so the target still builds and runs on a CI machine
# with the toolkit but no card.
if get_option('enable-cuda')
  foreach cuda_kernel_test: ['unittest_cuda_kernels_layernorm',
                             'unittest_cuda_kernels_gelu',
                             'unittest_cuda_kernels_fc_qs4cx']
    cuda_kernel_test_exe = executable(
      cuda_kernel_test,
      cuda_kernel_test + '.cpp',
      dependencies: unittest_nntrainer_deps + [cuda_dep],
      install: get_option('enable-test'),
      install_dir: application_install_dir
    )
    test(cuda_kernel_test, cuda_kernel_test_exe,
      args: ['--gtest_output=xml:@0@/@1@.xml'.format(
        meson.build_root(), cuda_kernel_test)],
      timeout: test_timeout,
      suite: 'unittests'
    )
  endforeach
endif

# DDTree core tests embed the golden vectors (ddtree_golden/build_golden.h), so
# this target is defined standalone to add that directory to its include path
# (the shared loop above can't set per-target include dirs). Embedding avoids a
# build-time data-file path that would not resolve when a cross-compiled binary
# runs on a separate test runner.
unittest_ddtree_exe = executable(
  'unittest_ddtree',
  'unittest_ddtree.cpp',
  include_directories: include_directories('models', 'ddtree_golden'),
  dependencies: unittest_nntrainer_deps,
  install: get_option('enable-test'),
  install_dir: application_install_dir
)
test('unittest_ddtree', unittest_ddtree_exe,
  args: ['--gtest_output=xml:@0@/@1@.xml'.format(meson.build_root(), 'unittest_ddtree')],
  timeout: test_timeout,
  suite: 'unittests'
)

unittest_memory_pool_exe = executable(
  'unittest_memory_pool',
  'memory' / 'unittest_memory_pool.cpp',
  include_directories: include_directories('models', 'memory'),
  dependencies: nntrainer_test_main_deps,
  install: get_option('enable-test'),
  install_dir: application_install_dir
)
test('unittest_memory_pool', unittest_memory_pool_exe,
  args: ['--gtest_output=xml:@0@/@1@.xml'.format(meson.build_root(), 'unittest_memory_pool')],
  timeout: test_timeout,
  suite: 'unittests'
)

unittest_inc = include_directories('.')

# subdir('memory')
subdir('compiler')
subdir('layers')
subdir('datasets')
subdir('models')
subdir('singleton')
if get_option('enable-tflite-interpreter')
  subdir('integration_tests')
endif
