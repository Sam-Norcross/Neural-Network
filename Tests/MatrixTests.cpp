#include <catch2/catch_test_macros.hpp>
#include "Matrix.h"
#include "Dual.h"
#include <nlohmann/json.hpp>
#include <chrono>

TEST_CASE("Matrix initialization and randomization", "[Matrix]") {
    Matrix<int> mat1(2, 2);

    mat1.randomize();   // Randomizes values within (-10, 10)

    // Check that matrix values are randomized within the bounds
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 2; c++) {
            CHECK(mat1.get(r, c) > -10);
            CHECK(mat1.get(r, c) < 10);
        }
    }

    // Reset matrix values
    mat1.get(0, 0) = 100;
    mat1.get(0, 1) = 100;
    mat1.get(1, 0) = 100;
    mat1.get(1, 1) = 100;

    // Randomize to within (-5, 5) and recheck
    mat1.randomize(-5, 5);

    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 2; c++) {
            CHECK(mat1.get(r, c) > -5);
            CHECK(mat1.get(r, c) < 5);
        }
    }

    // Check for a matrix of double values
    Matrix<double> mat2(2, 2);

    mat2.randomize();   // Randomizes values within (-10, 10)

    // Check that matrix values are randomized within the bounds
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 2; c++) {
            CHECK(mat2.get(r, c) > -10);
            CHECK(mat2.get(r, c) < 10);
        }
    }
}

TEST_CASE("Matrix get()", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int arr2[5] = {1, 2, 3, 4, 5};
    Matrix mat2(1, 5, arr2);

    int arr3[3] = {2, 3, 4};
    Matrix mat3(3, 1, arr3);

    int arr4[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat4(3, 2, arr4);

    CHECK(mat1.get(0, 0) == 1);
    CHECK(mat1.get(0, 1) == 2);
    CHECK(mat1.get(1, 0) == 3);
    CHECK(mat1.get(1, 1) == 4);

    CHECK(mat2.get(0, 0) == 1);
    CHECK(mat2.get(0, 4) == 5);

    CHECK(mat3.get(0, 0) == 2);
    CHECK(mat3.get(1, 0) == 3);
    CHECK(mat3.get(2, 0) == 4);

    CHECK(mat4.get(0, 0) == 1);
    CHECK(mat4.get(1, 1) == 4);
    CHECK(mat4.get(2, 1) == 6);
}

TEST_CASE("Matrix getRow() and getCol()", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int row0Arr[2] = {1, 2};
    Matrix row0(1, 2, row0Arr);

    int row1Arr[2] = {3, 4};
    Matrix row1(1, 2, row1Arr);

    int col0Arr[2] = {1, 3};
    Matrix col0(2, 1, col0Arr);

    int col1Arr[2] = {2, 4};
    Matrix col1(2, 1, col1Arr);

    CHECK(mat1.getRow(0) == row0);
    CHECK(mat1.getRow(1) == row1);
    CHECK(mat1.getCol(0) == col0);
    CHECK(mat1.getCol(1) == col1);
}

TEST_CASE("Matrix toString()", "{Matrix}") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);
    string mat1String = "[1, 2\n3, 4]";

    int arr2[5] = {1, 2, 3, 4, 5};
    Matrix mat2(1, 5, arr2);
    string mat2String = "[1, 2, 3, 4, 5]";

    int arr3[3] = {2, 3, 4};
    Matrix mat3(3, 1, arr3);
    string mat3String = "[2\n3\n4]";

    int arr4[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat4(3, 2, arr4);
    string mat4String = "[1, 2\n3, 4\n5, 6]";

    int arr5[6] = {2, 3, 4, 5, 6, 7};
    Matrix mat5(2, 3, arr5);
    string mat5String = "[2, 3, 4\n5, 6, 7]";

    CHECK(to_string(mat1) == mat1String);
    CHECK(to_string(mat2) == mat2String);
    CHECK(to_string(mat3) == mat3String);
    CHECK(to_string(mat4) == mat4String);
    CHECK(to_string(mat5) == mat5String);

}

TEST_CASE("Matrix equality", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);
    Matrix mat2(2, 2, arr1);
    CHECK(mat1 == mat2);

    int arr3[4] = {2, 2, 3, 4};
    Matrix mat3(2, 2, arr3);
    CHECK(mat1 != mat3);
}

TEST_CASE("Matrix numerical equality", "[Matrix]") {
    Matrix mat1 = zeros<double>(100, 100);
    Matrix mat2 = mat1;
    mat2 += 1e-20;

    CHECK(mat1 != mat2);
    CHECK(numericalEquality(mat1, mat2));
}

TEST_CASE("Matrix comparison operators", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int arr2[4] = {2, 3, 4, 5};
    Matrix mat2(2, 2, arr2);

    CHECK(mat1 < mat2);
    CHECK(mat1 <= mat2);
    CHECK(mat2 > mat1);
    CHECK(mat2 >= mat1);

    CHECK(mat1 <= mat1);
    CHECK(mat2 >= mat2);

    CHECK(mat1 > 0);
    CHECK(mat1 >= 1);
    CHECK(mat1 < 5);
    CHECK(mat1 <= 4);
}

TEST_CASE("Matrix copy", "[Matrix]") {

    // Check assigning a new matrix (mat2) to an existing matrix (mat1)
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    Matrix mat2 = mat1;

    CHECK(mat1 == mat2);

    // Check assigning an existing matrix (mat3) to an existing matrix (mat1)
    Matrix<int> mat3(2, 2);
    mat3 = mat1;

    CHECK(mat1 == mat3);
    CHECK(mat2 == mat3);

    // Check that editing the copy doesn't edit the original
    mat3.get(0, 0) = 100;

    CHECK(mat1.get(0, 0) == 1);
    CHECK(mat2.get(0, 0) == 1);
    CHECK(mat3.get(0, 0) == 100);
}

TEST_CASE("Matrix Addition", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);
    Matrix mat2(2, 2, arr1);

    int arr3[4] = {2, 4, 6, 8};
    Matrix mat3(2, 2, arr3);
    CHECK(mat1 + mat2 == mat3);
}

TEST_CASE("Matrix Subtraction", "[Matrix]") {
    int arr1[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat1(2, 3, arr1);
    Matrix mat2(2, 3, arr1);

    int arr3[6] = {0, 0, 0, 0, 0, 0};
    Matrix mat3(2, 3, arr3);
    CHECK(mat1 - mat2 == mat3);
}

TEST_CASE("Matrix Element-Wise Multiplication", "[Matrix]") {
    int arr1[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat1(2, 3, arr1);
    Matrix mat2(2, 3, arr1);

    int arr3[6] = {1, 4, 9, 16, 25, 36};
    Matrix mat3(2, 3, arr3);
    CHECK(mat1 * mat2 == mat3);
}

TEST_CASE("Matrix Element-Wise Division", "[Matrix]") {
    int arr1[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat1(2, 3, arr1);
    Matrix mat2(2, 3, arr1);

    int arr3[6] = {1, 1, 1, 1, 1, 1};
    Matrix mat3(2, 3, arr3);
    CHECK(mat1 / mat2 == mat3);
}

TEST_CASE("Matrix Multiplication 1x1", "[Matrix]") {
    int arr1[1] = {2};
    Matrix mat1(1, 1, arr1);

    int arr2[1] = {3};
    Matrix mat2(1, 1, arr2);

    int arr3[1] = {6};
    Matrix resultMat(1, 1, arr3);

    CHECK(mat1.matMul(mat2) == resultMat);
}

TEST_CASE("Matrix Multiplication 1x2 * 2x1", "[Matrix]") {
    int arr1[2] = {2, 3};
    Matrix mat1(1, 2, arr1);

    int arr2[2] = {3, 4};
    Matrix mat2(2, 1, arr2);

    int arr3[1] = {18};
    Matrix resultMat(1, 1, arr3);

    CHECK(mat1.matMul(mat2) == resultMat);
}

TEST_CASE("Matrix Multiplication 2x1 * 1x2", "[Matrix]") {
    int arr1[2] = {2, 3};
    Matrix mat1(2, 1, arr1);

    int arr2[2] = {3, 4};
    Matrix mat2(1, 2, arr2);

    int arr3[4] = {6, 8, 9, 12};
    Matrix resultMat(2, 2, arr3);

    CHECK(mat1.matMul(mat2) == resultMat);
}

TEST_CASE("Matrix Multiplication 2x2", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int arr2[4] = {2, 3, 4, 5};
    Matrix mat2(2, 2, arr2);

    int arr3[4] = {10, 13, 22, 29};
    Matrix resultMat(2, 2, arr3);

    CHECK(mat1.matMul(mat2) == resultMat);
}

TEST_CASE("Scalar Addition", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int addVal = 5;

    int arr3[4] = {6, 7, 8, 9};
    Matrix mat3(2, 2, arr3);

    CHECK(mat1 + addVal == mat3);
    CHECK(addVal + mat1 == mat3);
}

TEST_CASE("Scalar Subtraction", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int subVal = 5;

    int arr3[4] = {-4, -3, -2, -1};
    Matrix mat3(2, 2, arr3);

    CHECK(mat1 - subVal == mat3);

    int arr4[4] = {4, 3, 2, 1};
    Matrix mat4(2, 2, arr4);

    CHECK(subVal - mat1 == mat4);
}

TEST_CASE("Scalar Multiplication", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int multVal = 5;

    int arr3[4] = {5, 10, 15, 20};
    Matrix mat3(2, 2, arr3);

    CHECK(mat1 * multVal == mat3);
    CHECK(multVal * mat1 == mat3);
}

TEST_CASE("Scalar Division", "[Matrix]") {
    int arr1[4] = {2, 4, 6, 8};
    Matrix mat1(2, 2, arr1);

    int divVal = 2;

    int arr3[4] = {1, 2, 3, 4};
    Matrix mat3(2, 2, arr3);

    CHECK(mat1 / divVal == mat3);
}

TEST_CASE("Matrix transpose() 1x1", "[Matrix]") {
    int arr1[1] = {1};
    Matrix mat1(1, 1, arr1);

    CHECK(mat1.transpose() == mat1);
}

TEST_CASE("Matrix transpose() 2x1", "[Matrix]") {
    int arr1[2] = {1, 2};
    Matrix mat1(2, 1, arr1);

    int arr2[2] = {1, 2};
    Matrix mat2(1, 2, arr2);

    CHECK(mat1.transpose() == mat2);
    CHECK(mat2.transpose() == mat1);
}

TEST_CASE("Matrix transpose() 2x2", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int arr2[4] = {1, 3, 2, 4};
    Matrix mat2(2, 2, arr2);

    CHECK(mat1.transpose() == mat2);
    CHECK(mat2.transpose() == mat1);
}

TEST_CASE("Matrix transpose() 2x3", "[Matrix]") {
    int arr1[6] = {1, 2, 3, 4, 5, 6};
    Matrix mat1(2, 3, arr1);

    int arr2[6] = {1, 4, 2, 5, 3, 6};
    Matrix mat2(3, 2, arr2);

    CHECK(mat1.transpose() == mat2);
    CHECK(mat2.transpose() == mat1);
}

TEST_CASE("Matrix addition with Dual elements", "[Matrix]") {
    Dual<double, double> arr[4] = {Dual(1.0, 1.0), Dual(2.0, 1.0), Dual(3.0, 1.0), Dual(4.0, 1.0)};
    Matrix mat1(2, 2, arr);
    Matrix mat2(2, 2, arr);

    Dual<double, double> resultArr[4] = {Dual(2.0, 2.0), Dual(4.0, 2.0), Dual(6.0, 2.0), Dual(8.0, 2.0)};
    Matrix mat3(2, 2, resultArr);

    CHECK(mat1 + mat2 == mat3);
}

TEST_CASE("Matrix getValue() and getDerivative()", "[Matrix]") {
    Dual<double, double> arr[4] = {Dual(1.0, 1.0), Dual(2.0, 0.0), Dual(3.0, -1.0), Dual(4.0, -2.0)};
    Matrix mat(2, 2, arr);

    double vals[4] = {1.0, 2.0, 3.0, 4.0};
    double ders[4] = {1.0, 0.0, -1.0, -2.0};

    Matrix valMat = Matrix(2, 2, vals);
    Matrix derMat = Matrix(2, 2, ders);

    CHECK(getValue(mat) == valMat);
    CHECK(getDerivative(mat) == derMat);
}

TEST_CASE("Matrix map()", "[Matrix]") {
    int arr[4] = {1, 2, 3, 4};
    Matrix mat(2, 2, arr);

    int arrResult[4] = {2, 3, 4, 5};
    Matrix result(2, 2, arrResult);

    function func = [](int val){return val + 1;};
    mat.map(func);

    CHECK(mat == result);
}

TEST_CASE("Matrix exp()", "[Matrix]") {
    double arr[4] = {1.0, 2.0, 3.0, 4.0};
    Matrix mat(2, 2, arr);

    double arrResult[4] = {exp(1.0), exp(2.0), exp(3.0), exp(4.0)};
    Matrix result(2, 2, arrResult);

    CHECK(exp(mat) == result);
}

TEST_CASE("Scalar / matrix ", "[Matrix]") {
    double arr[4] = {1.0, 2.0, 3.0, 4.0};
    Matrix mat(2, 2, arr);

    double arrResult[4] = {5.0 / 1.0, 5.0 / 2.0, 5.0 / 3.0, 5.0 / 4.0};
    Matrix result(2, 2, arrResult);

    CHECK(5.0 / mat == result);
}

TEST_CASE("Matrix colAdd()", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int arr2[2] = {5, 1};
    Matrix colVec(2, 1, arr2);

    int resArr[4] = {6, 7, 4, 5};
    Matrix result(2, 2, resArr);

    CHECK(mat1.colAdd(colVec) == result);
}

TEST_CASE("Matrix colAdd() 5x1 + 5x1", "[Matrix]") {
    int arr1[5] = {1, 2, 3, 4, 5};
    Matrix mat1(5, 1, arr1);

    int arr2[5] = {3, 6, 9, 12, 15};
    Matrix colVec(5, 1, arr2);

    int resArr[5] = {4, 8, 12, 16, 20};
    Matrix result(5, 1, resArr);

    CHECK(mat1.colAdd(colVec) == result);
}

TEST_CASE("Matrix sumToColVec() for row vectors", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Matrix mat1(1, 9, arr1);

    int arr2[1] = {45};
    Matrix result(1, 1, arr2);

    CHECK(mat1.sumToColVec() == result);
}

TEST_CASE("Matrix sumToColVec() for row vectors #2", "[Matrix]") {
    double arr1[9] = {-0.222222, -0.444444, -0.666667, -0.888889, -1.111111, -1.333333, -1.555556, -1.777778, -2.000000};
    Matrix mat1(1, 9, arr1);

    double arr2[1] = {-10};
    Matrix result(1, 1, arr2);

    double diff = (mat1.sumToColVec() - result).sum();
    CHECK(diff < 1e-14);
    CHECK(diff > -1e-14);
}

TEST_CASE("Matrix sumToColVec()", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Matrix mat1(3, 3, arr1);

    int arr2[3] = {6, 15, 24};
    Matrix result(3, 1, arr2);

    CHECK(mat1.sumToColVec() == result);
}

TEST_CASE("Matrix/matrix +=, -=, *=, and /=", "[Matrix]") {
    int arrMat[4] = {1, 2, 3, 4};
    Matrix originalMat(2, 2, arrMat);
    Matrix mat1(2, 2, arrMat);

    int arrFac[4] = {1, 3, 5, 7};
    Matrix fac(2, 2, arrFac);

    mat1 += fac;
    CHECK(mat1 == originalMat + fac);

    mat1 -= fac;
    CHECK(mat1 == originalMat);

    mat1 *= fac;
    CHECK(mat1 == originalMat * fac);

    mat1 /= fac;
    CHECK(mat1 == originalMat);
}

TEST_CASE("Matrix/scalar +=, -=, *=, and /=", "[Matrix]") {
    int arrMat[4] = {1, 2, 3, 4};
    Matrix originalMat(2, 2, arrMat);
    Matrix mat1(2, 2, arrMat);

    int fac = 5;

    mat1 += fac;
    CHECK(mat1 == originalMat + fac);

    mat1 -= fac;
    CHECK(mat1 == originalMat);

    mat1 *= fac;
    CHECK(mat1 == originalMat * fac);

    mat1 /= fac;
    CHECK(mat1 == originalMat);
}

TEST_CASE("Matrix negation", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Matrix mat1(3, 3, arr1);

    int arr2[9] = {-1, -2, -3, -4, -5, -6, -7, -8, -9};
    Matrix result(3, 3, arr2);

    Matrix mat2 = -mat1;

    CHECK(-mat1 == result);
    CHECK(mat2 == result);

    mat2.get(0, 0) = 100;
    CHECK(mat2 != -mat1);   // Check that a new matrix is created, not just a copy
}

TEST_CASE("Matrix getSlice", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Matrix mat1(3, 3, arr1);

    int arr2[4] = {1, 2, 4, 5};
    Matrix mat2(2, 2, arr2);

    int arr3[4] = {5, 6, 8, 9};
    Matrix mat3(2, 2, arr3);

    int arr4[3] = {7, 8, 9};
    Matrix mat4(1, 3, arr4);

    CHECK(mat1.getSlice(0, 2, 0, 2) == mat2);
    CHECK(mat1.getSlice(1, mat1.getNumRows(), 1, mat1.getNumCols()) == mat3);
    CHECK(mat1.getSlice(2, 3, 0, 3) == mat4);
}

TEST_CASE("Matrix sum", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Matrix mat1(3, 3, arr1);

    Matrix mat2(1, 9, arr1);
    Matrix mat3(9, 1, arr1);

    CHECK(mat1.sum() == 45);
    CHECK(mat2.sum() == 45);
    CHECK(mat3.sum() == 45);

    int arr2[4] = {12, 11, 10, 9};
    Matrix mat4(2, 2, arr2);

    CHECK(mat4.sum() == 42);
}

TEST_CASE("Matrix setRow and setCol", "[Matrix]") {
    int arr1[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int arr2[3] = {0, 0, 0};

    Matrix mat1(3, 3, arr1);
    Matrix rowMat(1, 3, arr2);
    int resArr1[9] = {1, 2, 3, 0, 0, 0, 7, 8, 9};
    Matrix resMat1(3, 3, resArr1);

    mat1.setRow(1, rowMat);
    CHECK(mat1 == resMat1);



    Matrix mat2(3, 3, arr1);
    Matrix colMat(3, 1, arr2);
    int resArr2[9] = {1, 0, 3, 4, 0, 6, 7, 0, 9};
    Matrix resMat2(3, 3, resArr2);

    mat2.setCol(1, colMat);
    CHECK(mat2 == resMat2);
}

TEST_CASE("Matrix pow()", "[Matrix]") {
    int arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    int resArr1[4] = {1, 4, 9, 16};
    Matrix resMat1(2, 2, resArr1);

    CHECK(pow(mat1, 2) == resMat1);
}

TEST_CASE("Matrix logarithms", "[Matrix]") {
    double arr1[4] = {1, 2, 3, 4};
    Matrix mat1(2, 2, arr1);

    double logArr[4] = {log(1), log(2), log(3), log(4)};
    Matrix logMat(2, 2, logArr);

    double log10Arr[4] = {log10(1), log10(2), log10(3), log10(4)};
    Matrix log10Mat(2, 2, log10Arr);

    double log2Arr[4] = {log2(1), log2(2), log2(3), log2(4)};
    Matrix log2Mat(2, 2, log2Arr);

    CHECK(log(mat1) == logMat);
    CHECK(log10(mat1) == log10Mat);
    CHECK(log2(mat1) == log2Mat);
}

TEST_CASE("Matrix abs()", "[Matrix]") {
    double arr1[12] = {-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5};
    Matrix mat(3, 4, arr1);

    double arr2[12] = {6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5};
    Matrix result(3, 4, arr2);

    CHECK(abs(mat) == result);
}

TEST_CASE("Matrix ones(), zeros(), and fill()", "[Matrix]") {
    int onesArr[5] = {1, 1, 1, 1, 1};
    double zerosArr[6] = {0, 0, 0, 0, 0, 0};
    double fivesArr[4] = {5, 5, 5, 5};

    Matrix onesMat(5, 1, onesArr);
    Matrix zerosMat(3, 2, zerosArr);
    Matrix fivesMat(2, 2, fivesArr);

    CHECK(onesMat == ones<int>(5, 1));
    CHECK(zerosMat == zeros<double>(3, 2));
    CHECK(fivesMat == fill<double>(2, 2, 5.0));
}

TEST_CASE("Matrix range()", "[Matrix]") {
    double tol = 1e-15;

    Matrix<double> mat = range<double>(0.0, 10.0, 1.0);

    CHECK(mat.getNumRows() == 10);
    CHECK(mat.getNumCols() == 1);
    CHECK(mat.get(0, 0) == 0);
    CHECK(mat.get(1, 0) == 1);
    CHECK(mat.get(2, 0) == 2);
    CHECK(mat.get(8, 0) == 8);
    CHECK(mat.get(9, 0) == 9);



    Matrix<double> mat2 = range<double>(0.0, 1.2, 0.2);

    CHECK(mat2.getNumRows() == 6);
    CHECK(mat2.getNumCols() == 1);

    CHECK(abs(mat2.get(0, 0)) < tol);
    CHECK(abs(mat2.get(1, 0)) - 0.2 < tol);
    CHECK(abs(mat2.get(2, 0)) - 0.4 < tol);
    CHECK(abs(mat2.get(3, 0)) - 0.6 < tol);
    CHECK(abs(mat2.get(5, 0)) - 1.0 < tol);



    Matrix<double> mat3 = range<double>(0.333333, 1.333333, 0.333333);

    CHECK(mat3.getNumRows() == 3);
    CHECK(mat3.getNumCols() == 1);

    CHECK(abs(mat3.get(0, 0)) - 0.333333 < tol);
    CHECK(abs(mat3.get(1, 0)) - 0.666666 < tol);
    CHECK(abs(mat3.get(2, 0)) - 0.999999 < tol);
}

TEST_CASE("Matrix linspace()", "[Matrix]") {
    double tol = 1e-15;

    Matrix<int> mat = linspace<int>(0, 10, 10);

    CHECK(mat.getNumRows() == 10);
    CHECK(mat.getNumCols() == 1);
    CHECK(mat.get(0, 0) == 0);
    CHECK(mat.get(1, 0) == 1);
    CHECK(mat.get(2, 0) == 2);
    CHECK(mat.get(8, 0) == 8);
    CHECK(mat.get(9, 0) == 9);



    Matrix<double> mat2 = linspace<double>(0.0, 2.0, 8);

    CHECK(mat2.getNumRows() == 8);
    CHECK(mat2.getNumCols() == 1);
    CHECK(abs(mat2.get(0,0)) < tol);
    CHECK(abs(mat2.get(1,0) - 0.25) < tol);
    CHECK(abs(mat2.get(2,0) - 0.5) < tol);
    CHECK(abs(mat2.get(6,0) - 1.5) < tol);
    CHECK(abs(mat2.get(7,0) - 1.75) < tol);


}

TEST_CASE("Matrix JSON serialization", "[Matrix]") {
    Matrix<double> mat(5, 3);
    mat.randomize(-5.0, 5.0);

    nlohmann::json matJSON = mat;

    Matrix<double> matFromJSON = matJSON.get<Matrix<double>>();

    CHECK(mat == matFromJSON);
}

TEST_CASE("Large matrix addition", "[Matrix]") {
    int matSize = 10000;
    Matrix<double> mat1(matSize, matSize);
    mat1.randomize(-100.0, 100.0);

    Matrix<double> mat2(matSize, matSize);
    mat2.randomize(-100.0, 100.0);

    auto start = chrono::steady_clock::now();

    mat1 + mat2;  // No assertion, just intended to time the execution

    auto end = chrono::steady_clock::now();
    chrono::duration<double> duration = end - start;

    cout << "Matrix addition time for a " << matSize << "x" << matSize << " matrix: " << duration << " seconds" << endl;
}

TEST_CASE("Large matrix multiplication", "[Matrix]") {  // For testing efficiency--originally ran in 9s with matSize = 1000
    int matSize = 1000;
    Matrix<double> mat1(matSize, matSize);
    mat1.randomize(-100.0, 100.0);

    Matrix<double> mat2(matSize, matSize);
    mat2.randomize(-100.0, 100.0);

    auto start = chrono::steady_clock::now();

    mat1.matMul(mat2);  // No assertion, just intended to time the execution

    auto end = chrono::steady_clock::now();
    chrono::duration<double> duration = end - start;

    cout << "Matrix multiplication time for a " << matSize << "x" << matSize << " matrix: " << duration <<  endl;
}

TEST_CASE("Large matrix equality", "[Matrix]") {  // For testing efficiency
    int matSize = 20000;
    Matrix<double> mat1(matSize, matSize);
    mat1.randomize(-100.0, 100.0);

    Matrix<double> mat2(matSize, matSize);
    mat2.randomize(-100.0, 100.0);

    // matSize = 20000
    // 2D loop:
    // 1D loop:

    // Test unequal matrices (should be faster than equal matrices)
    auto start = chrono::steady_clock::now();

    bool falseBool = mat1 == mat2;  // No assertion, just intended to time the execution

    auto end = chrono::steady_clock::now();
    chrono::duration<double> duration1 = end - start;



    // Test equal matrices (should be faster than equal matrices)
    start = chrono::steady_clock::now();

    bool trueBool = mat1 == mat1;  // No assertion, just intended to time the execution

    end = chrono::steady_clock::now();
    chrono::duration<double> duration2 = end - start;



    // Display results
    cout << "Matrix equality time (unequal) for a " << matSize << "x" << matSize << " matrix: " << duration1 <<  endl;
    cout << "Matrix equality time (equal) for a " << matSize << "x" << matSize << " matrix: " << duration2 <<  endl;

    CHECK(falseBool == false);
    CHECK(trueBool == true);
}