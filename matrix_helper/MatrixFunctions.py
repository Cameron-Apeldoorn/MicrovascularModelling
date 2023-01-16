from petsc4py import PETSc
from mpi4py import MPI

def make_empty():
    junction = PETSc.Mat().create(comm=MPI.COMM_WORLD)
    junction.setSizes(((None, 5), (None, 5)))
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