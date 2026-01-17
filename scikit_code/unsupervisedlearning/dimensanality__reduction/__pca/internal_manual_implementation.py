################################################--- 2D-1D ---#############################################
"""
🎯 Goal of PCA

    Reduce dimensions while keeping as much important (variance) information as possible.

Example Dataset (2D → reduce to 1D)

    We have 3 points:
    X = {(2,0), (0,2), (3,3)}

Step 1: Organize data

    Matrix form (rows = samples, columns = features):
    X = [
        [2, 0],
        [0, 2],
        [3, 3]
        ]

Step 2: Mean center the data

    Column means:
        μx = (2 + 0 + 3) / 3 = 1.67
        μy = (0 + 2 + 3) / 3 = 1.67


    Subtract mean from each point:

        X_centered =
                    [
                    [2 - 1.67, 0 - 1.67],
                    [0 - 1.67, 2 - 1.67],
                    [3 - 1.67, 3 - 1.67]
                    ]
        X_centered =
                    [
                    [ 0.33, -1.67],
                    [-1.67,  0.33],
                    [ 1.33,  1.33]
                    ]

Step 3: Covariance matrix
    C = (1 / (n-1)) * (X_centered^T * X_centered)

    Result:
        C = [
            [1.67, 0.83],
            [0.83, 1.67]
            ]

Step 4: Eigen decomposition

    Eigenvalues:
        λ1 = 2.5
        λ2 = 0.83

    Eigenvectors:
        For λ1 → [ 0.71,  0.71]
        For λ2 → [-0.71,  0.71]

Step 5: Choose principal component

    Largest eigenvalue = 2.5 → take its eigenvector:
    PC1 = [0.71, 0.71]

Step 6: Transform data

    Project centered data onto PC1:
        Z = X_centered ⋅ PC1


    Calculation:

        Z = [
            [ 0.33, -1.67] ⋅ [0.71, 0.71] = -0.95
            [-1.67,  0.33] ⋅ [0.71, 0.71] = -0.95
            [ 1.33,  1.33] ⋅ [0.71, 0.71] =  1.90
            ]

✅ Final Reduced Data (1D)
    Z = { -0.95, -0.95, 1.90 }

🔑 Summary of PCA’s Internal Work

    Center the data
    Compute covariance matrix
    Find eigenvalues & eigenvectors
    Pick top eigenvectors
    Project data onto them
"""

################################################--- 3D-1D ---#############################################
"""
🎯 PCA Example (3D → 1D)

    We have 3 points in 3D space:
        X = {(2,2,2), (3,3,3), (4,4,4)}

Step 1: Organize data

    Matrix form:
        X =
            [   
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4]
            ]

Step 2: Mean center the data

    Column means:
        μ = (3, 3, 3)

    Subtract mean:
        X_centered =
                [
                [-1, -1, -1],
                [ 0,  0,  0],
                [ 1,  1,  1]
                ]

Step 3: Covariance matrix

    Formula:
        C = (1 / (n-1)) * (X_centered^T * X_centered)

    Result:
        C =
            [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1]
            ]

Step 4: Eigen decomposition

    Eigenvalues:
        λ1 = 3   (largest)
        λ2 = 0
        λ3 = 0


    Eigenvector for λ1:
        [1, 1, 1]^T

    Normalize:
        PC1 = [0.577, 0.577, 0.577]

Step 5: Projection (3D → 1D)
            Z=X_centered⋅PC1
    Project each centered point onto PC1:
        For (-1, -1, -1):
            -1*0.577 + -1*0.577 + -1*0.577 = -1.732

        For (0, 0, 0):
            0
        For (1, 1, 1):
            1*0.577 + 1*0.577 + 1*0.577 = 1.732

✅ Final Reduced Data (1D)
        Z = { -1.732, 0, 1.732 }

✨ Interpretation

The 3D points all lie on a straight line (the diagonal of the cube).
PCA found that line as the principal component, and the dataset is fully represented in 1D numbers along that line.
"""

################################################--- 3D-2D ---#############################################
"""
PCA Example (3D → 2D)

    We have 4 points in 3D space:
        X = {(2,0,0), (0,2,0), (0,0,2), (3,3,0)}

Step 1: Arrange data

    Matrix form:
        X =
            [
             [2, 0, 0],
             [0, 2, 0],
             [0, 0, 2],
             [3, 3, 0]
            ]

Step 2: Mean center the data

        Column means:
            μ = (1.25, 1.25, 0.5)

        Subtract mean:
            X_centered =
                        [
                          [ 0.75, -1.25, -0.5],
                          [-1.25,  0.75, -0.5],
                          [-1.25, -1.25,  1.5],
                          [ 1.75,  1.75, -0.5]
                        ]

Step 3: Covariance matrix

    Formula:
        C = (1 / (n-1)) * (X_centered^T * X_centered)

    After calculation:
        C =
            [
              [ 2.92,  2.42, -0.25],
              [ 2.42,  2.92, -0.25],
              [-0.25, -0.25,  0.33]
            ]

Step 4: Eigen decomposition

        Eigenvalues:
            λ1 ≈ 5.3
            λ2 ≈ 0.83
            λ3 ≈ 0.04

        Eigenvectors (directions):
            For λ1: [ 0.71,  0.71,  0 ]
            For λ2: [ 0.71, -0.71,  0 ]
            For λ3: [ 0,     0,     1 ]

Step 5: Pick top 2 components

        We want 2D → take eigenvectors of top 2 eigenvalues:
            PC1 = [ 0.71,  0.71,  0 ]
            PC2 = [ 0.71, -0.71,  0 ]

Step 6: Project data
        x=X_centered
        Projection Formula in PCA
            For each centered point x, the new coordinates are:
            z = x · [PC1, PC2]
            
            This means:
                New X (along PC1) = dot product of x with PC1
                New Y (along PC2) = dot product of x with PC2

        Example with First Point
            Take the first centered point:
            x1 = (0.75, -1.25, -0.5)
            Project onto PC1:
                z11 = x1 · PC1
                    = 0.75(0.71) + (-1.25)(0.71) + (-0.5)(0)
                    ≈ -0.35

            Project onto PC2:
                z12 = x1 · PC2
                    = 0.75(0.71) + (-1.25)(-0.71) + (-0.5)(0)
                    ≈ -1.41

        ✅ New 2D coordinate of point 1:
                (-0.35, -1.41)
        
         Do Same for Other Points
            
            For (-1.25, 0.75, -0.5):
                    (-0.35, 1.41)
            For (-1.25, -1.25, 1.5):
                    (-1.77, 0)
            For (1.75, 1.75, -0.5):
                    (2.47, 0)

        Doing this for all points:
                
                Z ≈
                    [
                     [-0.35, -1.41],
                     [-0.35,  1.41],
                     [-1.77,  0   ],
                     [ 2.47,  0   ]
                    ]

✅ Final Result
        Original 3D data reduced to 2D coordinates:
                { (-0.35, -1.41), (-0.35, 1.41), (-1.77, 0), (2.47, 0) }

✨ Interpretation
        PCA found the plane in 3D where the points vary the most.
        It dropped the least useful axis (the z-direction) since it had the smallest variance.
        Now the data lives in 2D but still preserves almost all information.
"""