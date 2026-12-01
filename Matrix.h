#include <iostream>
#include <random>
#include <string>
#include <functional>
#include <nlohmann/json.hpp>
#include <vector>

#include "MatrixException.h"

#pragma once
using namespace std;



// TODO:
// --replace get() with direct access of the underlying array
// --switch to use references instead of copying matrices
// --switch for loop order to be more efficient
// --replace pointer array (mat) with a vector to avoid pointer overhead?


template <typename T>
class Matrix {
public:

    // numRows and numCols are the number of rows and columns, respectively
    Matrix(int numRows, int numCols) : rows(numRows), cols(numCols), matSize(numRows * numCols), mat(numRows * numCols) {}

    Matrix(int numRows, int numCols, T arr[]) : rows(numRows), cols(numCols), matSize(numRows * numCols), mat(numRows * numCols) {
        for (int i = 0; i < matSize; i++) {
            mat[i] = arr[i];
        }
    }

    // Default constructor for use in Dataset initialization
    Matrix() : rows(-1), cols(-1), matSize(-1), mat(1) {}

    // Copy constructor
    Matrix(const Matrix& other) {
        rows = other.rows;
        cols = other.cols;
        matSize = other.matSize;

        mat = other.mat;//new T[matSize];
        // for (int i = 0; i < matSize; i++) {
        //     mat[i] = other.mat[i];
        // }
    }

    ~Matrix() {
        // delete [] mat;
    }

    // TODO--consider how to use/modify these
    T& get(int row, int col) {
        checkValidIndex(row, col);
        return mat[row * cols + col];
    }

    T& get(int i) const {
        return mat[i];
    }

    void set(int row, int col, T val) {
        checkValidIndex(row, col);
        mat[row * cols + col] = val;
    }

    void set(int i, T val) {
        if (i >= matSize) {
            string errMsg1 = "Index ";
            string errMsg2 = " is beyond the bounds of the matrix";
            throw MatrixException(errMsg1 + to_string(i) + errMsg2);
        }
        mat[i] = val;
    }

    vector<T>& operator[](int i) {  // No index checking for speed
        return mat[i];
    }

    vector<T> getMat() {
        return mat;
    }



    Matrix getRow(int row) {
        Matrix newMat(1, getNumCols());
        for (int c = 0; c < getNumCols(); c++) {
            // newMat.get(0, c) = get(row, c);
            newMat.mat[c] = mat[row * cols + c];
            // mat[row * cols + col]
        }
        return newMat;
    }

    Matrix getCol(int col) {
        Matrix newMat(getNumRows(), 1);
        for (int r = 0; r < getNumRows(); r++) {
            // mat.get(r, 0) = get(r, col);
            newMat.mat[r] = mat[r * cols + col];
        }
        return newMat;
    }

    void setRow(int row, const Matrix& rowMat) {
        if (rowMat.getNumRows() != 1 || rowMat.getNumCols() != getNumCols()) {
            throw MatrixException("Matrix of dimensions" + rowMat.dims() + " cannot be used as a row in a matrix of dimensions " + dims());
        }

        for (int c = 0; c < getNumCols(); c++) {
            // get(row, c) = rowMat.get(0, c);
            mat[row * cols + c] = rowMat.mat[c];
            // mat[row * cols + col]
        }
    }

    void setCol(int col, const Matrix& colMat) {
        if (colMat.getNumCols() != 1 || colMat.getNumRows() != getNumRows()) {
            throw MatrixException("Matrix of dimensions " + colMat.dims() + " cannot be used as a column in a matrix of dimensions " + dims());
        }

        for (int r = 0; r < getNumRows(); r++) {
            // get(r, col) = colMat.get(r, 0);
            mat[r * cols + col] = colMat.mat[r];
            // mat[row * cols + col]
        }
    }

    // Return a region of the matrix as a new matrix
    Matrix getSlice(int startRow, int endRow, int startCol, int endCol) {
        // Ranges do not include the final index (similar to the convention used in Python)

        Matrix newMat(endRow - startRow, endCol - startCol);
        for (int r = startRow; r < endRow; r++) {
            for (int c = startCol; c < endCol; c++) {
                // newMat.get(r - startRow, c - startCol) = get(r, c);
                newMat.mat[(r - startRow) * (endCol - startCol) + (c - startCol)] = mat[r * cols + c];
                // mat[row * cols + col]
            }
        }

        return newMat;
    }

    int getNumRows() const {
        return rows;
    }

    int getNumCols() const {
        return cols;
    }

    int getSize() const {
        return matSize;
    }

    void randomize() {
        randomize(-1.0, 1.0);
    }

    // Assigns random values to all matrix elements
    void randomize(T lowBound, T highBound) {
        mt19937 rng(random_device{}());
        uniform_real_distribution<double> dist(lowBound, highBound);

        #pragma omp parallel for
        for (int i = 0; i < matSize; i++) {
            mat[i] = dist(rng);
        }
    }

    // Copy assignment operator
    Matrix& operator=(const Matrix& other) {
        if (this == &other) {
            return *this;
        }

        // delete [] mat;

        rows = other.rows;
        cols = other.cols;
        matSize = other.matSize;

        mat = other.mat; //new T[matSize];
        // for (int i = 0; i < matSize; i++) {
        //     mat[i] = other.mat[i];
        // }

        return *this;
    }

    bool operator==(const Matrix& mat2) const {
        if (rows != mat2.rows || cols != mat2.cols) {
            return false;
        }

        // for (int r = 0; r < rows; r++) {
        //     for (int c = 0; c < cols; c++) {
        //         // Uses "cols" instead of "mat2.cols" because they are already checked to be equal
        //         if (mat[r * cols + c] != mat2.mat[r * cols + c]) {
        //             return false;
        //         }
        //     }
        // }

        // for (int i = 0; i < matSize; i++) {
        //     if (mat[i] != mat2.mat[i]) {
        //         return false;
        //     }
        // }

        // return true;



        // Hybrid algorithm--checks the first checkNum elements to take advantage of a speedup if the matrices are not
        // equal, then checks the rest of the matrix in a parallel loop
        // --The odds of two real matrices being equal is very small (especially for neural network weight matrices, so
        // checking the first several elements is a worthwhile sacrifice to get a speedup from not needing to check the
        // rest.
        int notEqual = 0;

        auto checkNum = (matSize < 10) ? matSize : 10;   // Determine how many elements to check initially

        #pragma omp parallel for reduction(+:notEqual)
        for (int i = 0; i < checkNum; i++) {
            notEqual += mat[i] != mat2.mat[i];  // False is 0, true is 1
        }

        // Checking here allows for an early return if any of the first checkNum elements are not equal
        if (notEqual != 0) {
            return false;
        }

        #pragma omp parallel for reduction(+:notEqual)
        for (int i = checkNum; i < matSize; i++) {
            notEqual += mat[i] != mat2.mat[i];  // False is 0, true is 1
        }
        return notEqual == 0;


    }

    bool operator<(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            throw MatrixException("Matrices of different dimensions cannot be compared with the < operator.");
        }

        for (int r = 0; r < getNumRows(); r++) {
            for (int c = 0; c < getNumCols(); c++) {
                // if (get(r, c) >= mat2.get(r, c)) {
                // Uses "cols" instead of "mat2.cols" because they are already checked to be equal
                if (mat[r * cols + c] >= mat2.mat[r * cols + c]) {
                    return false;
                }
            }
        }

        return true;
    }

    bool operator>(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            throw MatrixException("Matrices of different dimensions cannot be compared with the > operator.");
        }

        for (int r = 0; r < getNumRows(); r++) {
            for (int c = 0; c < getNumCols(); c++) {
                // if (get(r, c) <= mat2.get(r, c)) {
                // Uses "cols" instead of "mat2.cols" because they are already checked to be equal
                if (mat[r * cols + c] <= mat2.mat[r * cols + c]) {
                    return false;
                }
            }
        }

        return true;
    }

    bool operator<=(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            throw MatrixException("Matrices of different dimensions cannot be compared with the <= operator.");
        }

        for (int r = 0; r < getNumRows(); r++) {
            for (int c = 0; c < getNumCols(); c++) {
                // if (get(r, c) > mat2.get(r, c)) {
                // Uses "cols" instead of "mat2.cols" because they are already checked to be equal
                if (mat[r * cols + c] > mat2.mat[r * cols + c]) {
                    return false;
                }
            }
        }

        return true;
    }

    bool operator>=(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            throw MatrixException("Matrices of different dimensions cannot be compared with the >= operator.");
        }

        for (int r = 0; r < getNumRows(); r++) {
            for (int c = 0; c < getNumCols(); c++) {
                // if (get(r, c) < mat2.get(r, c)) {
                // Uses "cols" instead of "mat2.cols" because they are already checked to be equal
                if (mat[r * cols + c] < mat2.mat[r * cols + c]) {
                    return false;
                }
            }
        }

        return true;
    }

    template <typename U>
    bool operator<(U val) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // if (get(r, c) >= val) {
                if (mat[r * cols + c] >= val) {
                // mat[r * cols + c]
                    return false;
                }
            }
        }

        return true;
    }

    template <typename U>
    bool operator>(U val) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // if (get(r, c) <= val) {
                if (mat[r * cols + c] <= val) {
                    // mat[r * cols + c]
                    return false;
                }
            }
        }

        return true;
    }

    template <typename U>
    bool operator<=(U val) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // if (get(r, c) > val) {
                if (mat[r * cols + c] > val) {
                    return false;
                }
            }
        }

        return true;
    }

    template <typename U>
    bool operator>=(U val) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // if (get(r, c) < val) {
                if (mat[r * cols + c] < val) {
                    return false;
                }
            }
        }

        return true;
    }

    Matrix& operator+=(Matrix mat2) {
        *this = *this + mat2;
        return *this;
    }

    Matrix& operator-=(Matrix mat2) {
        *this = *this - mat2;
        return *this;
    }

    Matrix& operator*=(Matrix mat2) {
        *this = *this * mat2;
        return *this;
    }

    Matrix& operator/=(Matrix mat2) {
        *this = *this / mat2;
        return *this;
    }

    Matrix& operator+=(T val) {
        *this = *this + val;
        return *this;
    }

    Matrix& operator-=(T val) {
        *this = *this - val;
        return *this;
    }
    Matrix& operator*=(T val) {
        *this = *this * val;
        return *this;
    }
    Matrix& operator/=(T val) {
        *this = *this / val;
        return *this;
    }

    Matrix operator-() {    // Returns a new matrix that is equivalent to the original matrix * -1
        return -1 * Matrix(*this);
    }

    Matrix operator+(const Matrix& mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            string errMsg1 = "Incorrect dimensions: can't add matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException(errMsg1 + dims() + errMsg2 + mat2.dims());
        }

        Matrix newMat = Matrix(rows, cols);

        #pragma omp parallel for
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                newMat.mat[r * cols + c] = mat[r * cols + c] + mat2.mat[r * cols + c];  // mat[row * cols + col]
            }
        }

        return newMat;
    }

    Matrix operator-(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            string errMsg1 = "Incorrect dimensions: can't subtract matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException( errMsg1 + dims() + errMsg2 + mat2.dims());
        }

        Matrix newMat = Matrix(rows, cols);

        #pragma omp parallel for
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                newMat.mat[r * cols + c] = mat[r * cols + c] - mat2.mat[r * cols + c];
            }
        }

        return newMat;
    }

    Matrix operator*(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            string errMsg1 = "Incorrect dimensions: can't perform element-wise multiplication on matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException( errMsg1 + dims() + errMsg2 + mat2.dims());
        }

        Matrix newMat = Matrix(rows, cols);

        #pragma omp parallel for
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                newMat.mat[r * cols + c] = mat[r * cols + c] * mat2.mat[r * cols + c];
            }
        }

        return newMat;
    }

    Matrix operator/(Matrix mat2) {
        if (rows != mat2.rows || cols != mat2.cols) {
            string errMsg1 = "Incorrect dimensions: can't perform element-wise division on matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException( errMsg1 + dims() + errMsg2 + mat2.dims());
        }

        Matrix newMat = Matrix(rows, cols);

        #pragma omp parallel for
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                newMat.mat[r * cols + c] = mat[r * cols + c] / mat2.mat[r * cols + c];
            }
        }

        return newMat;
    }

    template <typename U>
    void updateAll(function<T(T, U)> func, U val) {
        // func(T, U) takes in the value in the original matrix and a new value and performs some operation

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // get(r, c) = func(get(r, c), val); //mat[r * cols + c]
                mat[r * cols + c] = func(mat[r * cols + c], val);
            }
        }
    }

    // Applies a function with one argument to all elements of the matrix
    void map(function<T(T)> func) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                mat[r * cols + c] = func(mat[r * cols + c]);
            }
        }
    }

    template <typename U>
    Matrix operator+(U scalar) {
        Matrix newMat = *this;

        function add = [](T x, U y) {return x + y;};
        newMat.updateAll(add, scalar);
        return newMat;
    }

    template <typename U>
    Matrix operator-(U scalar) {
        return operator+(-scalar);
    }

    template <typename U>
    Matrix operator*(U scalar) {
        Matrix newMat = *this;

        function mult = [](T x, U y) {return x * y;};
        newMat.updateAll(mult, scalar);
        return newMat;
    }

    template <typename U>
    Matrix operator/(U scalar) {
        Matrix newMat = *this;

        function div = [](T x, U y) {return x / y;};
        newMat.updateAll(div, scalar);
        return newMat;
    }

    Matrix matMul(const Matrix& mat2) const {
        if (cols != mat2.rows) {
            string errMsg1 = "Incorrect dimensions: can't multiply matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException(errMsg1 + dims() + errMsg2 + mat2.dims());
        }

        Matrix newMat = Matrix(rows, mat2.cols);

        double dotProduct = 0;

        #pragma omp parallel for reduction(+:dotProduct)
        for (int r1 = 0; r1 < rows; r1++) {     // Iterate over the rows of mat1
            for (int c2 = 0; c2 < mat2.cols; c2++) {    // Iterate over the cols of mat2
                for (int c1 = 0; c1 < cols; c1 ++) {    // Iterate over the cols of mat1/the rows of mat2
                    dotProduct += mat[r1 * cols + c1] * mat2.mat[c1 * mat2.cols + c2];
                    // mat[row * cols + col]
                }
                newMat.mat[r1 * newMat.cols + c2] = dotProduct;
                dotProduct = 0;
            }
        }

        return newMat;
    }

    // Adds each column of the matrix to colVec (a column vector), returns a matrix of the same size
    Matrix colAdd(Matrix colVec) {
        if (rows != colVec.rows) {
            string errMsg1 = "Incorrect dimensions: can't add columns of matrices with dimensions ";
            string errMsg2 = " and ";
            throw MatrixException(errMsg1 + dims() + errMsg2 + colVec.dims());
        }

        Matrix newMat = Matrix(rows, cols);

        for (int c = 0; c < cols; c++) {
            Matrix newCol = getCol(c) + colVec;

            for (int r = 0; r < rows; r++) {
                // newMat.get(r, c) = newCol.get(r, 0);
                newMat.mat[r * cols + c] = newCol.mat[r];
                //mat[r * cols + c]
            }
        }

        return newMat;
    }

    T sum() {
        T sumVal = 0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                sumVal += mat[r * cols + c];
            }
        }

        return sumVal;
    }

    // Sum rows, producing a column vector TODO--replace with sum() with an axis argument?
    Matrix sumToColVec() {
        Matrix newMat = Matrix(rows, 1);

        T rowSum = 0;
        for (int r = 0; r < getNumRows(); r++) {
            for (int c = 0; c < getNumCols(); c++) {
                rowSum += mat[r * cols + c];
            }
            newMat.mat[r] = rowSum;
            rowSum = 0;
        }

        return newMat;
    }

    Matrix transpose() {
        Matrix newMat = Matrix(cols, rows);

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                newMat.mat[c * rows + r] = mat[r * cols + c];
            }
        }

        return newMat;
    }

    void display() const {
        cout << to_string(*this) << endl;
    }

    string dims() const {
        string p1 = "(";
        string c = ", ";
        string p2 = ")";
        return p1 + to_string(rows) + c + to_string(cols) + p2;
    }

private:
    // T *mat;
    vector<T> mat;
    int rows;
    int cols;
    int matSize;

    void checkValidIndex(int row, int col) {
        if (row >= rows) {
            string errMsg1 = "Row index ";
            string errMsg2 = " is beyond the bounds of the matrix";
            throw MatrixException(errMsg1 + to_string(row) + errMsg2);
        }

        if (col >= cols) {
            string errMsg1 = "Column index ";
            string errMsg2 = " is beyond the bounds of the matrix";
            throw MatrixException(errMsg1 + to_string(col) + errMsg2);
        }
    }

};


// Functions to serialize and deserialize Matrix objects as JSON strings
template <typename T>
void to_json(nlohmann::json& j, const Matrix<T>& mat) {
    j["rows"] = mat.getNumRows();
    j["cols"] = mat.getNumCols();
    j["matSize"] = mat.getSize();

    j["mat"] = mat.getMat();

    // j["mat"] = nlohmann::json::array();
    // for (int i = 0; i < mat.getSize(); i++) {
    //     j["mat"].push_back(mat.get(i));
    // }
}

template <typename T>
void from_json(const nlohmann::json& j, Matrix<T>& mat) {
    mat = Matrix<T>(j.at("rows"), j.at("cols")); // TODO--add a better constructor to do this now that Matrix uses a vector

    // j.at("size").get_to(mat.size);

    if (mat.getSize() != j.at("matSize")) {
        throw MatrixException("Error serializing Matrix object to JSON: matrix size does not match the number of rows and columns");
    }

    // TODO--this is outdated, but could probably be completely replaced with a better constructor (as detailed in the above TODO)
    for (int i = 0; i < mat.getSize(); i++) {
        mat.get(i) = j.at("mat").at(i);
    }

}

template <typename T>
string to_string(Matrix<T> mat) {
    string matString = "[";
    for (int r = 0; r < mat.getNumRows(); r++) {
        for (int c = 0; c < mat.getNumCols(); c++) {
            matString += to_string(mat.get(r, c));
            if (c < mat.getNumCols() - 1) {
                matString += ", ";
            } else if (r < mat.getNumRows() - 1) {
                matString += "\n";
            }
        }
    }
    matString += "]";

    return matString;
}

// Checks if a matrix is equal to another to within a certain absolute tolerance
template <typename T>
bool numericalEquality(Matrix<T> mat1, Matrix<T> mat2, double tol) {
    Matrix diff = abs(mat1 - mat2);
    return diff < tol;
}

template <typename T>
bool numericalEquality(Matrix<T> mat1, Matrix<T> mat2) {
    return numericalEquality(mat1, mat2, 1e-16);
}


// Functions for easier matrix initialization
template <typename T>
Matrix<T> fill(int rows, int cols, T val) {
    Matrix<T> newMat = Matrix<T>(rows, cols);
    for (int r = 0; r < newMat.getNumRows(); r++) {
        for (int c = 0; c < newMat.getNumCols(); c++) {
            newMat.get(r, c) = val;
        }
    }

    return newMat;
}

template <typename T>
Matrix<T> zeros(int rows, int cols) {
    return fill(rows, cols, static_cast<T>(0));
}

template <typename T>
Matrix<T> ones(int rows, int cols) {
    return fill(rows, cols, static_cast<T>(1));
}

template <typename T>
Matrix<T> range(T start, T stop, T step) {  // stop is not included in the returned matrix
    int numPts = round((stop - start) / step);
    Matrix<T> mat(numPts, 1);

    for (int i = 0; i < numPts; i++) {
        mat.get(i, 0) = start + i * step;
    }

    return mat;
}

template <typename T>
Matrix<T> linspace(T start, T stop, int numPts) {   // stop is not included in the returned matrix
    T step = (stop - start) / numPts;
    Matrix<T> mat(numPts, 1);

    for (int i = 0; i < numPts; i++) {
        mat.get(i, 0) = start + i * step;
    }

    return mat;
}



// Extra operator functions to implement commutative operators
template <typename T, typename U>
Matrix<T> operator+(T scalar, Matrix<U> mat) {
    return mat + scalar;
}

template <typename T, typename U>
Matrix<T> operator-(T scalar, Matrix<U> mat) {
    Matrix newMat = mat;

    function customSubtract = [](T x, T y) {return y - x;};
    newMat.updateAll(customSubtract, scalar);
    return newMat;
}

template <typename T, typename U>
Matrix<T> operator*(U scalar, Matrix<T> mat) {
    return mat * scalar;
}

template <typename T, typename U>
Matrix<T> operator/(U scalar, Matrix<T> mat) {
    function customDiv = [=](T x) {return scalar / x;};

    mat.map(customDiv);
    return mat;
}

// Overloaded mathematical functions for Matrix() objects
template <typename T>
Matrix <T> abs(Matrix<T> mat) {
    function absFunc = [](T x) {return abs(x);};
    mat.map(absFunc);
    return mat;
}

template <typename T, typename U>
Matrix<T> pow(Matrix<T> mat, U exponent) {
    Matrix newMat = mat;

    function customPow = [=](T x) {return pow(x, exponent);};
    newMat.map(customPow);
    return newMat;
}

template <typename T>
Matrix<T> exp(Matrix<T> mat) {
    function expFunc = [](T x) {return exp(x);};
    mat.map(expFunc);
    return mat;
}

// Natural log
template <typename T>
Matrix<T> log(Matrix<T> mat) {
    function logFunc = [](T x) {return log(x);};
    mat.map(logFunc);
    return mat;
}

template <typename T>
Matrix<T> log10(Matrix<T> mat) {
    function log10Func = [](T x) {return log10(x);};
    mat.map(log10Func);
    return mat;
}

template <typename T>
Matrix<T> log2(Matrix<T> mat) {
    function log2Func = [](T x) {return log2(x);};
    mat.map(log2Func);
    return mat;
}