use std::fs::File;
use std::io::{self, Read};
use std::time::{SystemTime, Instant};
use rand::prelude::*;
use rayon::prelude::*;
use blas::sgemm;
// use wide::f32x8;

const INPUT_SIZE: usize = 784;
const HIDDEN_SIZE: usize = 256;
const OUTPUT_SIZE: usize = 10;
const TRAIN_SIZE: usize = 10000;
const TEST_SIZE: usize = 1000;
const BATCH_SIZE: usize = 16;
const EPOCHS: usize = 10;
const LEARNING_RATE: f32 = 0.05;
const PROGRESS_REPORT_FREQUENCY: usize = 500;  // How often to report progress (in batches)

struct NeuralNetwork {
    weights1: Vec<f32>,
    weights2: Vec<f32>,
    bias1: Vec<f32>,
    bias2: Vec<f32>,
    grad_weights1: Vec<f32>,
    grad_weights2: Vec<f32>,
    grad_bias1: Vec<f32>,
    grad_bias2: Vec<f32>,
    
    // Pre-allocated buffers for matrix operations
    grad_output_buffer: Vec<f32>,
    dx2_buffer: Vec<f32>,
    d_relu_buffer: Vec<f32>,
    
    // Pre-allocated buffers for transpose operations
    a_col_buffer: Vec<f32>,      // For matmul_at_b_accel
    b_col_buffer: Vec<f32>,      // For matmul_at_b_accel
    c_col_buffer: Vec<f32>,      // For matmul_at_b_accel
    c_row_buffer: Vec<f32>,      // For matmul_at_b_accel
}

#[derive(Default)]
struct TimingStats {
    data_loading: f32,
    matmul1: f32,
    bias1: f32,
    relu: f32,
    matmul2: f32,
    bias2: f32,
    softmax: f32,
    loss: f32,
    backward_output_grad: f32,
    backward_matmul_at_b: f32,
    backward_bias2: f32,
    backward_dx2: f32,
    backward_relu: f32,
    backward_matmul_at_b2: f32,
    backward_bias1: f32,
    weight_update: f32,
}

fn load_data(filename: &str, size: usize) -> Vec<f32> {
    let mut file = File::open(filename).expect("Error opening file");
    let mut buffer = vec![0u8; size * std::mem::size_of::<f32>()];
    file.read_exact(&mut buffer).expect("Error reading data");
    unsafe { buffer.align_to::<f32>().1.to_vec() }
}

fn load_labels(filename: &str, size: usize) -> Vec<i32> {
    let mut file = File::open(filename).expect("Error opening file");
    let mut buffer = vec![0u8; size * std::mem::size_of::<i32>()];
    file.read_exact(&mut buffer).expect("Error reading labels");
    unsafe { buffer.align_to::<i32>().1.to_vec() }
}

fn initialize_weights(size: usize) -> Vec<f32> {
    let scale = (2.0 / size as f32).sqrt();
    let mut rng = rand::thread_rng();
    (0..size)
        .map(|_| rng.gen::<f32>() * scale - scale / 2.0)
        .collect()
}

fn initialize_bias(size: usize) -> Vec<f32> {
    vec![0.0; size]
}

fn softmax(x: &mut [f32], batch_size: usize, size: usize) {
    for b in 0..batch_size {
        let start = b * size;
        let slice = &mut x[start..start + size];
        let max = slice.iter().fold(f32::MIN, |a, &b| a.max(b));
        let mut sum = 0.0;
        for val in slice.iter_mut() {
            *val = (*val - max).exp();
            sum += *val;
        }
        for val in slice.iter_mut() {
            *val = (*val / sum).max(1e-7);
        }
    }
}


// Helper function to convert from column-major back to row-major order
fn to_row_major(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut result = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            result[i * cols + j] = matrix[j * rows + i];
        }
    }
    result
}

// Helper function to convert from row-major to column-major order
fn to_column_major(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut result = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            result[j * rows + i] = matrix[i * cols + j];
        }
    }
    result
}


fn matmul_a_b(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // BLAS expects matrices in column-major order by default
    // Since our matrices are in row-major order, we'll transpose the operation:
    // C = B^T * A^T which is equivalent to C = (A * B) in row-major
    
    // Safety: This is safe because we're passing valid slices and dimensions
    unsafe {
        // Call sgemm (single-precision general matrix multiply)
        // C = alpha * op(A) * op(B) + beta * C
        sgemm(
            b'N',         // Don't transpose first matrix (B^T)
            b'N',         // Don't transpose second matrix (A^T)
            k as i32,     // Rows in result
            m as i32,     // Columns in result
            n as i32,     // Inner dimension
            1.0,          // alpha
            b,            // Matrix B
            k as i32,     // Leading dimension of B
            a,            // Matrix A
            n as i32,     // Leading dimension of A
            0.0,          // beta
            c,            // Matrix C (result)
            k as i32,     // Leading dimension of C
        );
    }
}

fn matmul_a_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    c.par_chunks_mut(k)
        .enumerate()
        .for_each(|(i, row)| {
            for j in 0..k {
                let mut sum = 0.0;
                for l in 0..n {
                    sum += a[i * n + l] * b[j * n + l];
                }
                row[j] = sum;
            }
        });
}

fn matmul_at_b(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // A: m×n -> A^T: n×m, B: m×k, Result: n×k
    c.par_chunks_mut(k)
        .enumerate()
        .for_each(|(i, row)| {
            for j in 0..k {
                let mut sum = 0.0;
                for l in 0..m {
                    sum += a[l * n + i] * b[l * k + j];
                }
                row[j] = sum;
            }
        });
}

// Accelerated implementation of A × B^T using BLAS
fn matmul_a_bt_accel(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // Convert input matrices to column-major order
    let a_col = to_column_major(a, m, n);
    let b_col = to_column_major(b, k, n);
    let mut c_col = vec![0.0; m * k];

    unsafe {
        sgemm(
            b'N',        // A is not transposed
            b'T',        // B is transposed
            m as i32,    // Rows of A
            k as i32,    // Cols of B^T
            n as i32,    // Cols of A
            1.0,         // alpha
            &a_col,      // Matrix A in column-major order
            m as i32,    // LDA = rows of A (column-major stride)
            &b_col,      // Matrix B in column-major order
            k as i32,    // LDB = rows of B (column-major stride)
            0.0,         // beta
            &mut c_col,  // Matrix C in column-major order
            m as i32,    // LDC = rows of C (column-major stride)
        );
    }

    // Convert result back to row-major order
    let c_row = to_row_major(&c_col, m, k);
    c.copy_from_slice(&c_row);
}

// New helper functions that work with pre-allocated buffers
fn to_column_major_in_place(matrix: &[f32], rows: usize, cols: usize, result: &mut Vec<f32>) {
    result.clear();
    result.resize(rows * cols, 0.0);
    for i in 0..rows {
        for j in 0..cols {
            // Safe indexing: j * rows + i < rows * cols
            debug_assert!(j * rows + i < rows * cols);
            result[j * rows + i] = matrix[i * cols + j];
        }
    }
}

fn to_row_major_in_place(matrix: &[f32], rows: usize, cols: usize, result: &mut Vec<f32>) {
    result.clear();
    result.resize(rows * cols, 0.0);
    for i in 0..rows {
        for j in 0..cols {
            // Safe indexing: i * cols + j < rows * cols
            debug_assert!(i * cols + j < rows * cols);
            result[i * cols + j] = matrix[j * rows + i];
        }
    }
}

// Helper function to verify matrix dimensions
fn verify_matrix_dimensions(name: &str, rows: usize, cols: usize, data: &[f32]) {
    assert_eq!(
        data.len(),
        rows * cols,
        "{}: Expected size {} × {} = {}, got length {}",
        name,
        rows,
        cols,
        rows * cols,
        data.len()
    );
}

// Modify the function signature to take buffers directly
fn matmul_at_b_accel(
    a: &[f32], 
    b: &[f32], 
    c: &mut [f32], 
    m: usize, 
    n: usize, 
    k: usize,
    a_col_buffer: &mut Vec<f32>,
    b_col_buffer: &mut Vec<f32>,
    c_col_buffer: &mut Vec<f32>,
    c_row_buffer: &mut Vec<f32>
) {
    // Verify input dimensions
    verify_matrix_dimensions("Matrix A", m, n, a);
    verify_matrix_dimensions("Matrix B", m, k, b);
    verify_matrix_dimensions("Matrix C", n, k, c);
    
    // Use provided buffers for column-major conversions
    to_column_major_in_place(a, m, n, a_col_buffer);
    to_column_major_in_place(b, m, k, b_col_buffer);
    
    // Ensure c_col_buffer has correct size
    c_col_buffer.clear();
    c_col_buffer.resize(n * k, 0.0);

    unsafe {
        sgemm(
            b'T',        // A is transposed
            b'N',        // B is not transposed
            n as i32,    // Rows of A^T
            k as i32,    // Cols of B
            m as i32,    // Cols of A^T
            1.0,         // alpha
            a_col_buffer, // Matrix A in column-major order
            m as i32,    // LDA = rows of original A (column-major stride)
            b_col_buffer, // Matrix B in column-major order
            m as i32,    // LDB = rows of B (column-major stride)
            0.0,         // beta
            c_col_buffer,  // Matrix C in column-major order
            n as i32,    // LDC = rows of C (column-major stride)
        );
    }

    // Convert result back to row-major order using provided buffer
    to_row_major_in_place(c_col_buffer, n, k, c_row_buffer);
    c.copy_from_slice(c_row_buffer);
}

fn relu_forward_optimized(x: &mut [f32]) {
    let num_threads = rayon::current_num_threads();
    let chunk_size = x.len() / num_threads + 1;

    x.par_chunks_mut(chunk_size)
        .for_each(|chunk| {
            for val in chunk.iter_mut() {
                *val = val.max(0.0);
            }
        });
}

fn relu_backward_optimized(grad: &mut [f32], x: &[f32]) {
    let num_threads = rayon::current_num_threads();
    let chunk_size = grad.len() / num_threads + 1;

    grad.par_chunks_mut(chunk_size)
        .zip(x.par_chunks(chunk_size))
        .for_each(|(grad_chunk, x_chunk)| {
            for (g, &x_val) in grad_chunk.iter_mut().zip(x_chunk) {
                *g *= if x_val > 0.0 { 1.0 } else { 0.0 };
            }
        });
}


fn bias_forward(x: &mut [f32], bias: &[f32], _batch_size: usize, size: usize) {
    x.par_chunks_mut(size)
        .zip(bias)
        .for_each(|(chunk, &b)| {
            chunk.iter_mut().for_each(|val| *val += b);
        });
}

fn forward(nn: &NeuralNetwork, input: &[f32], hidden: &mut [f32], output: &mut [f32], batch_size: usize, timing: &mut TimingStats) {
    let start = Instant::now();
    matmul_a_b(input, &nn.weights1, hidden, batch_size, INPUT_SIZE, HIDDEN_SIZE);
    timing.matmul1 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    bias_forward(hidden, &nn.bias1, batch_size, HIDDEN_SIZE);
    timing.bias1 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    relu_forward_optimized(hidden);
    timing.relu += start.elapsed().as_secs_f32();

    let start = Instant::now();
    matmul_a_b(hidden, &nn.weights2, output, batch_size, HIDDEN_SIZE, OUTPUT_SIZE);
    timing.matmul2 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    bias_forward(output, &nn.bias2, batch_size, OUTPUT_SIZE);
    timing.bias2 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    softmax(output, batch_size, OUTPUT_SIZE);
    timing.softmax += start.elapsed().as_secs_f32();
}

fn cross_entropy_loss(output: &[f32], labels: &[i32], batch_size: usize) -> f32 {
    let mut total_loss = 0.0;
    for b in 0..batch_size {
        total_loss -= output[b * OUTPUT_SIZE + labels[b] as usize].max(1e-7).ln();
    }
    total_loss / batch_size as f32
}

fn zero_grad(grad: &mut [f32]) {
    grad.fill(0.0);
}

fn bias_backward(grad_bias: &mut [f32], grad: &[f32], batch_size: usize, size: usize) {
    grad_bias.par_iter_mut()
        .enumerate()
        .for_each(|(i, grad_b)| {
            let mut local_sum = 0.0;
            for b in 0..batch_size {
                local_sum += grad[b * size + i];
            }
            *grad_b = local_sum;
        });
}

fn backward(nn: &mut NeuralNetwork, input: &[f32], hidden: &[f32], output: &[f32], labels: &[i32], batch_size: usize, timing: &mut TimingStats) {
    // Create temporary buffers to avoid borrow checker issues
    let mut temp_grad_weights1 = vec![0.0; HIDDEN_SIZE * INPUT_SIZE];
    let mut temp_grad_weights2 = vec![0.0; OUTPUT_SIZE * HIDDEN_SIZE];
    
    zero_grad(&mut temp_grad_weights1);
    zero_grad(&mut temp_grad_weights2);
    zero_grad(&mut nn.grad_bias1);
    zero_grad(&mut nn.grad_bias2);

    // Use pre-allocated grad_output_buffer
    let grad_output = &mut nn.grad_output_buffer;
    
    let start = Instant::now();
    grad_output.copy_from_slice(output);
    for b in 0..batch_size {
        grad_output[b * OUTPUT_SIZE + labels[b] as usize] -= 1.0;
    }
    timing.backward_output_grad += start.elapsed().as_secs_f32();
    
    // Use pre-allocated dx2_buffer
    let dx2 = &mut nn.dx2_buffer;
    let start = Instant::now();
    matmul_a_bt_accel(&grad_output, &nn.weights2, dx2, batch_size, OUTPUT_SIZE, HIDDEN_SIZE);
    timing.backward_dx2 += start.elapsed().as_secs_f32();
    
    // Use pre-allocated d_relu_buffer
    let d_relu_out = &mut nn.d_relu_buffer;
    d_relu_out.copy_from_slice(dx2);
    
    let start = Instant::now();
    relu_backward_optimized(d_relu_out, hidden);
    timing.backward_relu += start.elapsed().as_secs_f32();
    
    let start = Instant::now();
    matmul_at_b_accel(
        input, 
        d_relu_out, 
        &mut temp_grad_weights1, 
        batch_size, 
        INPUT_SIZE, 
        HIDDEN_SIZE,
        &mut nn.a_col_buffer,
        &mut nn.b_col_buffer,
        &mut nn.c_col_buffer,
        &mut nn.c_row_buffer
    );
    // Copy the results back
    nn.grad_weights1.copy_from_slice(&temp_grad_weights1);
    timing.backward_matmul_at_b2 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    bias_backward(&mut nn.grad_bias2, grad_output, batch_size, OUTPUT_SIZE);
    timing.backward_bias2 += start.elapsed().as_secs_f32();

    let start = Instant::now();
    bias_backward(&mut nn.grad_bias1, d_relu_out, batch_size, HIDDEN_SIZE);
    timing.backward_bias1 += start.elapsed().as_secs_f32();
}

fn update_weights(nn: &mut NeuralNetwork, timing: &mut TimingStats) {
    let start = Instant::now();
    
    // Update weights1 (largest array)
    nn.weights1.par_chunks_mut(1024)
        .zip(nn.grad_weights1.par_chunks(1024))
        .for_each(|(w, gw)| {
            w.iter_mut()
             .zip(gw.iter())
             .for_each(|(w, &gw)| {
                 *w -= LEARNING_RATE * gw;
             });
        });

    // Update weights2
    nn.weights2.par_chunks_mut(1024)
        .zip(nn.grad_weights2.par_chunks(1024))
        .for_each(|(w, gw)| {
            w.iter_mut()
             .zip(gw.iter())
             .for_each(|(w, &gw)| {
                 *w -= LEARNING_RATE * gw;
             });
        });

    // Update biases (these are smaller, so we can use smaller chunks)
    nn.bias1.par_chunks_mut(64)
        .zip(nn.grad_bias1.par_chunks(64))
        .for_each(|(b, gb)| {
            b.iter_mut()
             .zip(gb.iter())
             .for_each(|(b, &gb)| {
                 *b -= LEARNING_RATE * gb;
             });
        });

    nn.bias2.par_chunks_mut(64)
        .zip(nn.grad_bias2.par_chunks(64))
        .for_each(|(b, gb)| {
            b.iter_mut()
             .zip(gb.iter())
             .for_each(|(b, &gb)| {
                 *b -= LEARNING_RATE * gb;
             });
        });

    timing.weight_update += start.elapsed().as_secs_f32();
}

fn train(nn: &mut NeuralNetwork, x_train: &[f32], y_train: &[i32]) {
    let num_batches = TRAIN_SIZE / BATCH_SIZE;
    
    for epoch in 0..EPOCHS {
        println!("Starting epoch {}/{}", epoch + 1, EPOCHS);
        let mut total_loss = 0.0;
        let mut total_correct = 0;
        let epoch_start = Instant::now();
        let mut timing = TimingStats::default();

        for batch in 0..num_batches {
            let start_time = Instant::now();
            let mut hidden = vec![0.0; BATCH_SIZE * HIDDEN_SIZE];
            let mut output = vec![0.0; BATCH_SIZE * OUTPUT_SIZE];
            
            let data_start = Instant::now();
            let start_idx = batch * BATCH_SIZE;
            let input_slice = &x_train[start_idx * INPUT_SIZE..(start_idx + BATCH_SIZE) * INPUT_SIZE];
            let label_slice = &y_train[start_idx..start_idx + BATCH_SIZE];
            timing.data_loading += data_start.elapsed().as_secs_f32();
            
            forward(nn, input_slice, &mut hidden, &mut output, BATCH_SIZE, &mut timing);
            
            let loss_start = Instant::now();
            let loss = cross_entropy_loss(&output, label_slice, BATCH_SIZE);
            timing.loss += loss_start.elapsed().as_secs_f32();
            total_loss += loss;

            let batch_correct = (0..BATCH_SIZE).filter(|&i| {
                let pred = output[i * OUTPUT_SIZE..(i + 1) * OUTPUT_SIZE]
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .unwrap()
                    .0;
                pred == label_slice[i] as usize
            }).count();
            total_correct += batch_correct;

            backward(nn, input_slice, &hidden, &output, label_slice, BATCH_SIZE, &mut timing);
            update_weights(nn, &mut timing);

            if (batch + 1) % PROGRESS_REPORT_FREQUENCY == 0 {
                let elapsed = start_time.elapsed().as_secs_f32();
                println!(
                    "Epoch {}/{}, Progress: {}/{} batches ({:.1}%), Time per batch: {:.4}s",
                    epoch + 1,
                    EPOCHS,
                    batch + 1,
                    num_batches,
                    ((batch + 1) as f32 / num_batches as f32) * 100.0,
                    elapsed
                );
            }
        }

        let epoch_time = epoch_start.elapsed().as_secs_f32();
        println!(
            "\nEpoch {}/{} completed in {:.2}s",
            epoch + 1,
            EPOCHS,
            epoch_time
        );
        println!(
            "Loss: {:.4}, Accuracy: {:.2}%, Avg time per batch: {:.4}s\n",
            total_loss / num_batches as f32,
            100.0 * total_correct as f32 / TRAIN_SIZE as f32,
            epoch_time / num_batches as f32
        );

        let ms_scale_factor = 1000.0;
        // Print timing breakdown per batch (averaged over {} batches):
        println!("Timing breakdown per batch (averaged over {} batches):", num_batches);
        println!("Forward pass:");
        println!("  Data loading:    {:.6}ms", timing.data_loading / num_batches as f32 * ms_scale_factor);
        println!("  First matmul:    {:.6}ms", timing.matmul1 / num_batches as f32 * ms_scale_factor);
        println!("  First bias:      {:.6}ms", timing.bias1 / num_batches as f32 * ms_scale_factor);
        println!("  ReLU:            {:.6}ms", timing.relu / num_batches as f32 * ms_scale_factor);
        println!("  Second matmul:   {:.6}ms", timing.matmul2 / num_batches as f32 * ms_scale_factor);
        println!("  Second bias:     {:.6}ms", timing.bias2 / num_batches as f32 * ms_scale_factor);
        println!("  Softmax:         {:.6}ms", timing.softmax / num_batches as f32 * ms_scale_factor);
        println!("  Loss:            {:.6}ms", timing.loss / num_batches as f32 * ms_scale_factor);
        println!("Backward pass:");
        println!("  Output gradient: {:.6}ms", timing.backward_output_grad / num_batches as f32 * ms_scale_factor);
        println!("  First matmul:   {:.6}ms", timing.backward_matmul_at_b / num_batches as f32 * ms_scale_factor);
        println!("  First bias:     {:.6}ms", timing.backward_bias2 / num_batches as f32 * ms_scale_factor);
        println!("  Second matmul:  {:.6}ms", timing.backward_dx2 / num_batches as f32 * ms_scale_factor);
        println!("  ReLU:           {:.6}ms", timing.backward_relu / num_batches as f32 * ms_scale_factor);
        println!("  Third matmul:   {:.6}ms", timing.backward_matmul_at_b2 / num_batches as f32 * ms_scale_factor);
        println!("  Second bias:    {:.6}ms", timing.backward_bias1 / num_batches as f32 * ms_scale_factor);
        println!("  Weight update:  {:.6}ms", timing.weight_update / num_batches as f32 * ms_scale_factor);
        println!();
    }
}

fn initialize_neural_network() -> NeuralNetwork {
    // Calculate maximum buffer sizes needed
    let max_a_col_size = BATCH_SIZE * INPUT_SIZE;  // For backward pass
    let max_b_col_size = BATCH_SIZE * HIDDEN_SIZE; // For backward pass
    let max_c_col_size = INPUT_SIZE * HIDDEN_SIZE; // For backward pass
    let max_c_row_size = INPUT_SIZE * HIDDEN_SIZE; // For backward pass

    NeuralNetwork {
        weights1: initialize_weights(HIDDEN_SIZE * INPUT_SIZE),
        weights2: initialize_weights(OUTPUT_SIZE * HIDDEN_SIZE),
        bias1: initialize_bias(HIDDEN_SIZE),
        bias2: initialize_bias(OUTPUT_SIZE),
        grad_weights1: vec![0.0; HIDDEN_SIZE * INPUT_SIZE],
        grad_weights2: vec![0.0; OUTPUT_SIZE * HIDDEN_SIZE],
        grad_bias1: vec![0.0; HIDDEN_SIZE],
        grad_bias2: vec![0.0; OUTPUT_SIZE],
        
        // Pre-allocated buffers with exact sizes needed
        grad_output_buffer: vec![0.0; BATCH_SIZE * OUTPUT_SIZE],
        dx2_buffer: vec![0.0; BATCH_SIZE * HIDDEN_SIZE],
        d_relu_buffer: vec![0.0; BATCH_SIZE * HIDDEN_SIZE],
        
        // Pre-allocated buffers for transpose operations
        a_col_buffer: vec![0.0; max_a_col_size],
        b_col_buffer: vec![0.0; max_b_col_size],
        c_col_buffer: vec![0.0; max_c_col_size],
        c_row_buffer: vec![0.0; max_c_row_size],
    }
}

fn verify_matmul_implementations() {
    println!("Verifying matrix multiplication implementations...");
    
    // Test dimensions
    let m = 128; // rows of A
    let n = 128; // cols of A, rows of B transposed
    let k = 128;  // cols of B transposed
    
    let mut rng = rand::thread_rng();
    
    // Initialize random matrices
    let a: Vec<f32> = (0..m * n).map(|_| rng.gen::<f32>()).collect();
    let b: Vec<f32> = (0..k * n).map(|_| rng.gen::<f32>()).collect();
    
    // For A^T × B we need a different B matrix of size m×k
    let b2: Vec<f32> = (0..m * k).map(|_| rng.gen::<f32>()).collect();
    
    // Initialize result matrices
    let mut c1 = vec![0.0; m * k];    // For A × B^T
    let mut c2 = vec![0.0; n * k];    // For A^T × B
    let mut c3 = vec![0.0; m * k];    // For A × B^T accelerated
    let mut c4 = vec![0.0; n * k];    // For A^T × B accelerated

    // Create a temporary NeuralNetwork for testing
    let mut nn = initialize_neural_network();
    
    // Run all implementations
    println!("Running A × B^T implementations...");
    matmul_a_bt(&a, &b, &mut c1, m, n, k);
    matmul_a_bt_accel(&a, &b, &mut c3, m, n, k);
    
    println!("Running A^T × B implementations...");
    matmul_at_b(&a, &b2, &mut c2, m, n, k);
    matmul_at_b_accel(
        &a, 
        &b2, 
        &mut c4, 
        m, 
        n, 
        k,
        &mut nn.a_col_buffer,
        &mut nn.b_col_buffer,
        &mut nn.c_col_buffer,
        &mut nn.c_row_buffer
    );
    
    // Helper function to check if two matrices are approximately equal
    fn matrices_equal(a: &[f32], b: &[f32], epsilon: f32) -> bool {
        if a.len() != b.len() {
            println!("Matrix size mismatch: {} vs {}", a.len(), b.len());
            return false;
        }
        a.iter().zip(b.iter()).enumerate().all(|(i, (&x, &y))| {
            let equal = (x - y).abs() < epsilon;
            if !equal {
                println!("Mismatch at index {}: {} vs {}", i, x, y);
            }
            equal
        })
    }
    
    // Compare results
    let epsilon = 1e-4; // Tolerance for floating point comparisons
    
    println!("\nComparing A × B^T implementations:");
    if matrices_equal(&c1, &c3, epsilon) {
        println!("✅ matmul_a_bt matches accelerated version");
    } else {
        println!("❌ matmul_a_bt does NOT match accelerated version");
    }
    
    println!("\nComparing A^T × B implementations:");
    if matrices_equal(&c2, &c4, epsilon) {
        println!("✅ matmul_at_b matches accelerated version");
    } else {
        println!("❌ matmul_at_b does NOT match accelerated version");
    }
    
    println!("\nMatrix multiplication verification complete\n");
}

fn analyze_matmul_performance() {
    let batch_size = 4;
    let input_size = 784;
    let hidden_size = 2048;

    let input = vec![1.0; batch_size * input_size];
    let d_relu_out = vec![1.0; batch_size * hidden_size];
    let mut grad_weights1 = vec![0.0; input_size * hidden_size];
    let mut nn = initialize_neural_network();

    let start = Instant::now();
    matmul_at_b_accel(
        &input, 
        &d_relu_out, 
        &mut grad_weights1, 
        batch_size, 
        input_size, 
        hidden_size,
        &mut nn.a_col_buffer,
        &mut nn.b_col_buffer,
        &mut nn.c_col_buffer,
        &mut nn.c_row_buffer
    );
    let duration = start.elapsed();

    println!("Matrix multiplication performance:");
    println!("Input size: {} × {}", batch_size, input_size);
    println!("d_relu_out size: {} × {}", batch_size, hidden_size);
    println!("Result size: {} × {}", input_size, hidden_size);
    println!("Execution time: {:?}", duration);
}

fn diagnose_matmul_performance() {
    let batch_size = 4;
    let input_size = 784;
    let hidden_size = 2048;

    let input = vec![1.0; batch_size * input_size];
    let d_relu_out = vec![1.0; batch_size * hidden_size];
    let mut grad_weights1 = vec![0.0; input_size * hidden_size];
    let mut nn = initialize_neural_network();

    let start = Instant::now();
    let iterations = 1000;
    
    for _ in 0..iterations {
        matmul_at_b_accel(
            &input, 
            &d_relu_out, 
            &mut grad_weights1, 
            batch_size, 
            input_size, 
            hidden_size,
            &mut nn.a_col_buffer,
            &mut nn.b_col_buffer,
            &mut nn.c_col_buffer,
            &mut nn.c_row_buffer
        );
    }
    
    let duration = start.elapsed();
    let total_bytes_written = (input_size * hidden_size * 4 * iterations) as f64;
    let bandwidth = total_bytes_written / duration.as_secs_f64() / 1_000_000_000.0; // GB/s

    println!("Diagnostic Results:");
    println!("Total iterations: {}", iterations);
    println!("Total time: {:?}", duration);
    println!("Estimated memory bandwidth: {:.2} GB/s", bandwidth);
    println!("Matrix dimensions: {} × {} × {}", batch_size, input_size, hidden_size);
}

fn main() -> io::Result<()> {
    let seed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let _rng = rand::rngs::StdRng::seed_from_u64(seed);

    // Verify matrix multiplication implementations
    verify_matmul_implementations();

    let mut nn = initialize_neural_network();
    
    // Ensure the paths are correct
    let x_train = load_data("mnist_data/X_train.bin", TRAIN_SIZE * INPUT_SIZE);
    let y_train = load_labels("mnist_data/y_train.bin", TRAIN_SIZE);
    let _x_test = load_data("mnist_data/X_test.bin", TEST_SIZE * INPUT_SIZE);
    let _y_test = load_labels("mnist_data/y_test.bin", TEST_SIZE);

    // Print first image
    for i in 0..28 {
        for j in 0..28 {
            print!("{}", if x_train[i * 28 + j] > 0.0 { "X" } else { " " });
        }
        println!();
    }

    print!("First 10 training labels: ");
    for i in 0..10 {
        print!("{} ", y_train[i]);
    }
    println!();

    train(&mut nn, &x_train, &y_train);

    analyze_matmul_performance();

    diagnose_matmul_performance();

    Ok(())
}
