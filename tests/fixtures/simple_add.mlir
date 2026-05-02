func.func @main(%A: tensor<2x3xf32>, %B: tensor<2x3xf32>, %out: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %C = linalg.add ins(%A, %B : tensor<2x3xf32>, tensor<2x3xf32>)
                 outs(%out : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %C : tensor<2x3xf32>
}
