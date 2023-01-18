from petsc4py import PETSc
from mpi4py import MPI
from haemodynamics.BloodflowHelper import haematocrit_distribution_function

def make_empty(block_rows = 5, block_columns = 5):
    junction = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    junction.setSizes(((None, block_rows), (None, block_columns)))
    junction.setType('seqaij')
    junction.setFromOptions()
    junction.setUp()
    junction.assemble()
    return junction

def make_junction(row,col):
    junction = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    junction.setSizes(((None, 5), (None, 5)))
    junction.setType('seqaij')
    junction.setFromOptions()
    junction.setUp()
    junction[row,col] = 1
    junction.assemble()
    return junction

def impose_junction(starting_block, junction_block, scale = 1):
    
    junction_block = junction_block.duplicate(True)
    if starting_block == None:
        junction_block.scale(scale)
        starting_block = junction_block
    else:
        starting_block = starting_block.duplicate(True)
        starting_block.axpy(scale, junction_block)

    return starting_block

def identity_row_vector(row_length, I_loc):
    V = PETSc.Vec().create()
    V.setSizes(row_length)
    V.setFromOptions()
    V.setUp()
    V[I_loc] = 1

    return V

def prolongation_bifurcation(x_hat_length = 12, x_length = 15):
    P = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    P.setSizes(((None, x_length),(None, x_hat_length)))
    P.setType('seqaij')
    P.setFromOptions()
    P.setUp()
    P[0,0] = 1
    P[1,4] = 1
    P[1,8] = 1
    P[2,1] = 1
    P[3,2] = 1
    P[4,3] = 1
    P[5,4] = 1
    P[6,5] = 1
    P[7,6] = 1
    P[8,3] = 1
    P[9,7] = 1
    P[10,8] = 1
    P[11,9] = 1
    P[12,10] = 1
    P[13,3] = 1
    P[14,11] = 1
    P.assemble()

    return P

def prolongation_bifurcation_h(h_results, u_results, radius_list, segments_in_bifurcation, x_hat_length = 7, x_length = 9):
    u_parent = u_results[5*segments_in_bifurcation[0][0]+1]
    u_alpha = u_results[5*segments_in_bifurcation[0][2]+0]
    u_beta = u_results[5*segments_in_bifurcation[0][3]+0]

    r_parent = radius_list[segments_in_bifurcation[0][0]]
    r_alpha = radius_list[segments_in_bifurcation[0][2]]
    r_beta = radius_list[segments_in_bifurcation[0][3]]

    H_parent = h_results[3*segments_in_bifurcation[0][0]+0]

    alpha, beta = haematocrit_distribution_function(u_parent, u_alpha, u_beta, r_parent, r_alpha, r_beta, H_parent)

    P = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    P.setSizes(((None, x_length),(None, x_hat_length)))
    P.setType('seqaij')
    P.setFromOptions()
    P.setUp()
    P[0,0] = 1
    P[1,1] = 1
    P[2,2] = 1
    P[3,1] = alpha
    P[4,3] = 1
    P[5,4] = 1
    P[6,1] = beta
    P[7,5] = 1
    P[8,6] = 1
    P.assemble()

    return P

def prolongation_generator(num_segments, bifurcation_count, bifurcation_list, segment_area_list):
    '''
    This is a function to generate the prolongation matrix used to reduce the degrees of freedom associated with the bifurcation constraints.
    At the bifurcation the constraints are: u1 = a2/a1*u2 + a3/a1*u3, p1 = p2, and p1 = p3
    The matrix is of size MxN where M is 5 times the number of segments, and N is M - 3 times the number of bifurcations.
    Each row in the prolongation matrix defines the transformation applied to the reduce system to achieve the full system.
    Untouched degrees of freedom have identity rows and reduced degrees of freedom have the approriate combination of degrees
    
    Inputs:
            num_segments = integer specifying the number of segments in the system
            bifurcation_count = integer specifying the number of bifurcations in the system
            bifurcation_list = an nx3 list specifying which segments are involved in bifurcations
            segment_area_list = an nx1 list specifying the area of each segments
    Outputs:
            P = a prolongation matrix of size MxN
    '''
    # initialize the matrix
    P = PETSc.Mat().create(comm=MPI.COMM_WORLD)

    # set the matrix sizes
    x_length = num_segments*5
    x_hat_length = x_length - bifurcation_count
    P.setSizes(((None, x_length),(None, x_hat_length)))

    in_segment_iterator = 0
    segment_iterator = 0
    column_iterator = 0

    # for segments in num_segments
    #   for rows in 5:
    #       if segment in bifurcation_list[:][0] = segment_iterator:
    #           
    #           p[]

    P = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    return P

def construct_block_diagonal(blocks):
    block_nums = len(blocks)    
    rows, cols = blocks[0].getSizes()
    #print("rows = ", rows)
    #print("cols = ", cols)
    empty = make_empty(rows[0],cols[0])
    temp = []
    nest_list = []
    for i in range(block_nums):
        temp.append(empty)
    for i in range(block_nums):
        nest_list.append(temp)
    # i = 0
    # j = 0
    # print("nest_list = ")
    # for i in range(block_nums):
    #     for j in range(block_nums):
    #         nest_list[i][j].view()
    i = 0
    for block in blocks:
        #print("i = ", i, " j = ", j)
        #block.view()
        nest_list[i][i] = block
        #print("########## BLOCK INFORMATION ##########")
        #block.view()
        i+=1



    # print("nest_list = ")
    # for i in range(block_nums):
    #     for j in range(block_nums):
    #         nest_list[i][j].view()
    
    A = PETSc.Mat().create()
    A.setSizes([block_nums * rows[0], block_nums * cols[0]])
    A.setFromOptions()
    A.setUp()
    for it in range(block_nums):
        for il in range(rows[0]):
            for jl in range(cols[0]):
                #print(il,jl,nest_list[it][jt].getValue(il,jl))
                A.setValue(il+rows[0]*it, jl+cols[0]*it, blocks[it].getValue(il,jl))

    A.assemble()

    return A