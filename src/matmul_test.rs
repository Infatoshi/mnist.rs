use rand::prelude::*;
use blas::sgemm;

// Helper function to print a matrix for debugging
fn print_matrix(name: &str, matrix: &[f32], rows: usize, cols: usize) {
    println!("\n{}:", name);
    for i in 0..rows {
        for j in 0..cols {
            print!("{:8.3} ", matrix[i * cols + j]);
        }
        println!();
    }
}

// Helper function to generate a test matrix with predictable values
fn generate_test_matrix(rows: usize, cols: usize, start_val: f32) -> Vec<f32> {
    (0..rows * cols).map(|i| start_val + i as f32).collect()
}

// Helper function to compare matrices with detailed error reporting
fn compare_matrices(a: &[f32], b: &[f32], epsilon: f32, name: &str) -> bool {
    if a.len() != b.len() {
        println!("❌ {} - Size mismatch: {} vs {}", name, a.len(), b.len());
        return false;
    }

    let mut max_diff = 0.0f32;
    let mut diff_count = 0;
    let mut first_diff_idx = 0;

    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (x - y).abs();
        if diff > epsilon {
            if diff_count == 0 {
                first_diff_idx = i;
            }
            diff_count += 1;
            max_diff = max_diff.max(diff);
        }
    }

    if diff_count > 0 {
        println!("❌ {} - Differences found:", name);
        println!("   First difference at index {}: {} vs {}", 
                first_diff_idx, a[first_diff_idx], b[first_diff_idx]);
        println!("   Total differences: {}", diff_count);
        println!("   Maximum difference: {}", max_diff);
        false
    } else {
        println!("✅ {} - Matrices match within epsilon {}", name, epsilon);
        true
    }
}

// Naive implementation of A × B^T
fn matmul_a_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // A: m×n, B: k×n -> B^T: n×k, Result: m×k
    for i in 0..m {
        for j in 0..k {
            let mut sum = 0.0;
            for l in 0..n {
                sum += a[i * n + l] * b[j * n + l];
            }
            c[i * k + j] = sum;
        }
    }
}

// Naive implementation of A^T × B
fn matmul_at_b(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // A: m×n -> A^T: n×m, B: m×k, Result: n×k
    for i in 0..n {
        for j in 0..k {
            let mut sum = 0.0;
            for l in 0..m {
                sum += a[l * n + i] * b[l * k + j];
            }
            c[i * k + j] = sum;
        }
    }
}

// Helper function to validate BLAS parameters
fn validate_sgemm_params(trans_a: u8, trans_b: u8, m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32) -> bool {
    // Basic parameter validation based on BLAS requirements
    if ![b'N', b'T'].contains(&trans_a) || ![b'N', b'T'].contains(&trans_b) {
        return false;
    }

    // Get matrix dimensions after potential transposition
    let (a_rows, a_cols) = if trans_a == b'N' { (m, k) } else { (k, m) };
    let (b_rows, b_cols) = if trans_b == b'N' { (k, n) } else { (n, k) };

    // Validate leading dimensions
    // For non-transposed matrices, leading dimension must be >= max(1, rows)
    // For transposed matrices, leading dimension must be >= max(1, cols)
    if trans_a == b'N' && lda < a_rows || trans_a == b'T' && lda < a_cols {
        return false;
    }
    if trans_b == b'N' && ldb < b_rows || trans_b == b'T' && ldb < b_cols {
        return false;
    }
    if ldc < m.max(1) {
        return false;
    }

    true
}

// Helper function to try all BLAS parameter combinations
fn try_all_sgemm_combinations(a: &[f32], b: &[f32], expected: &[f32], m: usize, n: usize, k: usize, test_name: &str) -> (u8, u8, i32, i32, i32) {
    let trans_options = [b'N', b'T'];
    
    println!("\nTrying all combinations for {}:", test_name);
    
    let mut best_diff = f32::INFINITY;
    let mut best_params = (b'N', b'N', 0, 0, 0);
    
    for &trans_a in &trans_options {
        for &trans_b in &trans_options {
            // Calculate valid leading dimensions based on BLAS requirements
            let lda_min = if trans_a == b'N' { m } else { k };
            let ldb_min = if trans_b == b'N' { k } else { n };
            let ldc_min = m;

            // Try the minimum valid dimensions and actual dimensions
            let lda_options = [lda_min.max(1) as i32];
            let ldb_options = [ldb_min.max(1) as i32];
            let ldc_options = [ldc_min.max(1) as i32];

            for &lda in &lda_options {
                for &ldb in &ldb_options {
                    for &ldc in &ldc_options {
                        // Validate parameters before attempting BLAS call
                        if !validate_sgemm_params(
                            trans_a, trans_b,
                            m as i32, n as i32, k as i32,
                            lda, ldb, ldc
                        ) {
                            println!(
                                "Skipping invalid parameters: trans_a={}, trans_b={}, lda={}, ldb={}, ldc={}",
                                trans_a as char, trans_b as char, lda, ldb, ldc
                            );
                            continue;
                        }

                        let mut result = vec![0.0; m * k];
                        unsafe {
                            sgemm(
                                trans_a,
                                trans_b,
                                m as i32,
                                k as i32,
                                n as i32,
                                1.0,
                                a,
                                lda,
                                b,
                                ldb,
                                0.0,
                                &mut result,
                                ldc,
                            );
                        }

                        // Calculate max difference
                        let max_diff = result.iter()
                            .zip(expected.iter())
                            .map(|(&x, &y)| (x - y).abs())
                            .fold(0.0, f32::max);
                        
                        println!(
                            "trans_a={}, trans_b={}, lda={}, ldb={}, ldc={}, max_diff={}",
                            trans_a as char, trans_b as char, lda, ldb, ldc, max_diff
                        );
                        
                        if max_diff < best_diff {
                            best_diff = max_diff;
                            best_params = (trans_a, trans_b, lda, ldb, ldc);
                        }
                        
                        if max_diff < 1e-5 {
                            println!("\nFound exact match!");
                            println!("Parameters: trans_a={}, trans_b={}, lda={}, ldb={}, ldc={}", 
                                   trans_a as char, trans_b as char, lda, ldb, ldc);
                            return (trans_a, trans_b, lda, ldb, ldc);
                        }
                    }
                }
            }
        }
    }
    
    println!("\nNo exact match found. Best parameters:");
    println!("trans_a={}, trans_b={}, lda={}, ldb={}, ldc={} (diff={})", 
           best_params.0 as char, best_params.1 as char, best_params.2, 
           best_params.3, best_params.4, best_diff);
    
    best_params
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

// Accelerated implementation of A^T × B using BLAS
fn matmul_at_b_accel(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // Convert input matrices to column-major order
    let a_col = to_column_major(a, m, n);
    let b_col = to_column_major(b, m, k);
    let mut c_col = vec![0.0; n * k];

    unsafe {
        sgemm(
            b'T',        // A is transposed
            b'N',        // B is not transposed
            n as i32,    // Rows of A^T
            k as i32,    // Cols of B
            m as i32,    // Cols of A^T
            1.0,         // alpha
            &a_col,      // Matrix A in column-major order
            m as i32,    // LDA = rows of original A (column-major stride)
            &b_col,      // Matrix B in column-major order
            m as i32,    // LDB = rows of B (column-major stride)
            0.0,         // beta
            &mut c_col,  // Matrix C in column-major order
            n as i32,    // LDC = rows of C (column-major stride)
        );
    }

    // Convert result back to row-major order
    let c_row = to_row_major(&c_col, n, k);
    c.copy_from_slice(&c_row);
}

fn test_small_matrices() {
    println!("\n=== Testing with small matrices ===");
    
    // Small test case with known values
    let m = 2;  // rows of A
    let n = 2;  // cols of A, cols of B
    let k = 2;  // rows of B

    // Create test matrices with known values
    let a = vec![
        1.0, 2.0,   // 2×2 matrix A
        4.0, 5.0
    ];
    
    let b = vec![
        7.0, 8.0,    // 2×2 matrix B
        10.0, 11.0
    ];

    // For A^T × B test, we need a different B matrix
    let b2 = vec![
        1.0, 2.0,         // 2×2 matrix B2
        3.0, 4.0
    ];

    // Initialize result matrices
    let mut c1 = vec![0.0; m * k];    // For naive A × B^T
    let mut c2 = vec![0.0; m * k];    // For accelerated A × B^T
    let mut c3 = vec![0.0; n * k];    // For naive A^T × B
    let mut c4 = vec![0.0; n * k];    // For accelerated A^T × B

    // Test A × B^T
    println!("\nTesting A × B^T:");
    println!("Matrix dimensions: A({}×{}), B({}×{}), C({}×{})", m, n, k, n, m, k);
    print_matrix("A", &a, m, n);
    print_matrix("B", &b, k, n);
    
    matmul_a_bt(&a, &b, &mut c1, m, n, k);
    print_matrix("Expected Result", &c1, m, k);
    
    matmul_a_bt_accel(&a, &b, &mut c2, m, n, k);
    print_matrix("Accelerated Result", &c2, m, k);
    compare_matrices(&c1, &c2, 1e-5, "A × B^T small test");
    
    // Test A^T × B
    println!("\nTesting A^T × B:");
    println!("Matrix dimensions: A^T({}×{}), B({}×{}), C({}×{})", n, m, m, k, n, k);
    print_matrix("A", &a, m, n);
    print_matrix("B2", &b2, m, k);
    
    matmul_at_b(&a, &b2, &mut c3, m, n, k);
    print_matrix("Expected Result", &c3, n, k);
    
    matmul_at_b_accel(&a, &b2, &mut c4, m, n, k);
    print_matrix("Accelerated Result", &c4, n, k);
    compare_matrices(&c3, &c4, 1e-5, "A^T × B small test");
}

fn test_random_matrices() {
    println!("\n=== Testing with random matrices ===");
    
    let sizes = [(4, 4, 4), (16, 16, 16), (32, 32, 32), (256, 256, 256)];
    let mut rng = rand::thread_rng();

    for &(m, n, k) in sizes.iter() {
        println!("\nTesting matrices of size:");
        println!("A × B^T: A({}×{}), B({}×{}), C({}×{})", m, n, k, n, m, k);
        println!("A^T × B: A^T({}×{}), B({}×{}), C({}×{})", n, m, m, k, n, k);

        // Generate random matrices
        let a: Vec<f32> = (0..m * n).map(|_| rng.gen::<f32>()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.gen::<f32>()).collect();
        let b2: Vec<f32> = (0..m * k).map(|_| rng.gen::<f32>()).collect();

        // Initialize result matrices
        let mut c1 = vec![0.0; m * k];
        let mut c2 = vec![0.0; m * k];
        let mut c3 = vec![0.0; n * k];
        let mut c4 = vec![0.0; n * k];

        // Test A × B^T
        matmul_a_bt(&a, &b, &mut c1, m, n, k);
        matmul_a_bt_accel(&a, &b, &mut c2, m, n, k);
        compare_matrices(&c1, &c2, 1e-4, &format!("A × B^T {}×{}", m, k));

        // Test A^T × B
        matmul_at_b(&a, &b2, &mut c3, m, n, k);
        matmul_at_b_accel(&a, &b2, &mut c4, m, n, k);
        compare_matrices(&c3, &c4, 1e-4, &format!("A^T × B {}×{}", n, k));
    }
}

fn main() {
    // Test with small matrices for visual verification
    test_small_matrices();

    // Test with random matrices of various sizes
    test_random_matrices();
} 