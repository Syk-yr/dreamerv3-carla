import osqp
import numpy as np

from scipy import sparse
import matplotlib.pyplot as plt
class Solve_osqp:
    def __init__(self) -> None:
        self.w_fem_pos_deviation = 100
        self.w_path_length = 1
        self.w_ref_deviation = 1
        self.w_curvature_constraint_slack_var = 10
        self.curvature_constraint = 0.4
        self.scale_factor = 1.0
        

    def solve_osqp(self,ref_points,avg_len): #,mmid
        # 计算参数数量
        self.ref_points = ref_points
        # plt.plot([x[0] for x in mmid],[x[1] for x in mmid],"x")
        # point_x = [i[0] for i in ref_points]
        # point_y = [i[1] for i in ref_points]
        self.avg_len = avg_len**2
        self.num_of_points = len(self.ref_points)
        self.num_of_pos_variables = self.num_of_points * 2
        self.num_of_slack_variables = self.num_of_points - 2
        self.num_of_all_variables = self.num_of_pos_variables + self.num_of_slack_variables
        # 计算约束数量
        self.num_of_var_constraints = self.num_of_all_variables #点的边界约束 + 松弛变量约束
        self.num_of_cur_constraints = self.num_of_points - 2 #曲率约束
        self.num_of_all_constraints = self.num_of_cur_constraints + self.num_of_var_constraints
        self.linner = []
        for i in range(1,self.num_of_points - 1):
            self.linner.append(self.CalLinearizedFemPos(i))

        # Define problem data
        P = sparse.csc_matrix(self.get_P(),shape=(self.num_of_all_variables,self.num_of_all_variables))
        q = self.get_q()
        A = sparse.csc_matrix(self.get_A(),shape=(self.num_of_all_constraints,self.num_of_all_variables))
        l,u= self.get_bounds()
        # Create an OSQP object
        prob = osqp.OSQP()

        # Setup workspace and change alpha parameter
        prob.setup(P, q, A, l, u, alpha=1.0,time_limit=1e-3,max_iter=500)
        # # Solve problem
        res = prob.solve()
        # res = osqp.solve(P=P, q=q, A=A, l=l, u=u, alpha=1.0,time_limit=1e-3,max_iter=100)
        
        # Check solver status
        if res.info.status != 'solved':
            return ref_points,False
        # plt.plot(point_x,point_y,"x-",label='path')
        plt.figure(figsize=(20,12))
        point_x = [res.x[i*2] for i in range(self.num_of_points)]
        point_y = [res.x[i*2+1] for i in range(self.num_of_points)]
        # plt.plot(point_x,point_y,'-',label='optim path')
        # plt.scatter(point_x,point_y,c='r')
        # plt.grid(False)#默认True，风格线。 
        # plt.xticks([])#不显示x坐标轴 
        # plt.yticks([])#不显示y坐标轴
        # plt.axis('off')#关闭所有坐标轴
        # plt.legend()
        # plt.show()
        # plt.savefig('draw_picture/公路学报/path.png', format='png', bbox_inches='tight', transparent=True, dpi=600)
        return np.array([[res.x[i*2],res.x[i*2+1],self.ref_points[i][2]] for i in range(self.num_of_points)]),True
        
        
        
        

    def get_P(self):
        #  Three quadratic penalties are involved:
        #  1. Penalty x on distance between middle point and point by finite element
        #  estimate平滑度
        #  2. Penalty y on path length 长度的惩罚
        #  3. Penalty z on difference between points and reference points 相对于原始点的偏移量的代价

        #  x‘Px
        #  x = [P0,P1,...,P5]
        #  General formulation of P matrix is as below(with 6 points as an example):
        #  I is a two by two identity matrix, X, Y, Z represents x * I, y * I, z * I
        #  0 is a two by two zero matrix
        #  |X+Y+Z, -2X-Y,   X,       0,       0,       0,       ...|
        #  |0,     5X+2Y+Z, -4X-Y,   X,       0,       0,       ...|
        #  |0,     0,       6X+2Y+Z, -4X-Y,   X,       0,       ...|
        #  |0,     0,       0,       6X+2Y+Z, -4X-Y,   X        ...|
        #  |0,     0,       0,       0,       5X+2Y+Z, -2X-Y    ...|
        #  |0,     0,       0,       0,       0,       X+Y+Z    ...|
        #  |0,     0,       0,       0,       0,       0,       0,       ...|
        #  |0,     0,       0,       0,       0,       0,       0, 0,       ...|
        #  |0,     0,       0,       0,       0,       0,       0, 0, 0,       ...|
        #  |0,     0,       0,       0,       0,       0,       0, 0, 0, 0,       ...|
        Maxtrix_P=[[] for i in range(self.num_of_all_variables)]
        #   // 一列一列输入
        for col in range(2):
            Maxtrix_P[col].append((col,self.w_fem_pos_deviation + self.w_path_length  + self.w_ref_deviation))
        for col in range(2,4):
            Maxtrix_P[col].append((col - 2,-2.0 * self.w_fem_pos_deviation - self.w_path_length))
            Maxtrix_P[col].append((col, 5.0 * self.w_fem_pos_deviation + 2.0 * self.w_path_length + self.w_ref_deviation))
        for col in range(4,self.num_of_pos_variables- 4):
            Maxtrix_P[col].append((col - 4, self.w_fem_pos_deviation))
            Maxtrix_P[col].append((col-2, -4.0 * self.w_fem_pos_deviation - self.w_path_length))
            Maxtrix_P[col].append((col, 6.0 * self.w_fem_pos_deviation + 2.0 * self.w_path_length + self.w_ref_deviation))
        for col in range(self.num_of_pos_variables - 4,self.num_of_pos_variables - 2):
            Maxtrix_P[col].append((col - 4, self.w_fem_pos_deviation))
            Maxtrix_P[col].append((col - 2, -4.0 * self.w_fem_pos_deviation - self.w_path_length))
            Maxtrix_P[col].append((col, 5.0 * self.w_fem_pos_deviation + 2.0 * self.w_path_length + self.w_ref_deviation))
        for col in range(self.num_of_pos_variables - 2,self.num_of_pos_variables):
            Maxtrix_P[col].append((col - 4, self.w_fem_pos_deviation))
            Maxtrix_P[col].append((col - 2, -2.0 * self.w_fem_pos_deviation - self.w_path_length))
            Maxtrix_P[col].append((col, self.w_fem_pos_deviation + self.w_path_length + self.w_ref_deviation))

        # //将矩阵转化为一维向量
        ind_p = 0
        P_indptr=[]
        P_data=[]
        P_indices=[]
        for i in range(self.num_of_all_variables):
            P_indptr.append(ind_p) #列索引
            for raw_data_pair in Maxtrix_P[i]:
                P_data.append(raw_data_pair[1] * 2.0)
                P_indices.append(raw_data_pair[0]) #行索引
                ind_p += 1

        P_indptr.append(ind_p)
        return (P_data,P_indices,P_indptr)

    def get_q(self):
        q = np.zeros((self.num_of_all_variables,))
        for i in range(self.num_of_points):
            q[2 * i] = -2.0 * self.w_ref_deviation * self.ref_points[i][0]
            q[2 * i + 1] = -2.0 * self.w_ref_deviation * self.ref_points[i][1]
        for i in range(self.num_of_slack_variables):
            q[self.num_of_pos_variables + i] = self.w_curvature_constraint_slack_var
        return q

    def get_A(self):        
        #   /**
        #    * 约束分别为边界约束和曲率约束
        #    * 以6个点为例，分别有12个点边界约束，4个松弛变量约束，以及4个曲率约束 因此A 矩阵为20 * 16
        #    * slack松弛变量在不等式的左边，因此为负数
        #    * */
        A = [[] for i in range(self.num_of_all_variables)]
        for i in range(self.num_of_all_variables):
            A[i].append((i, 1.0))
        for i in range(self.num_of_pos_variables,self.num_of_all_variables):
            A[i].append((i + self.num_of_slack_variables, -1.0 * self.scale_factor))
      
        # //按照列插入，从上往下插入
        for i in range(2,self.num_of_points):
            A[i * 2].append((i - 2 + self.num_of_all_variables, self.linner[i - 2][4] * self.scale_factor))
            A[i * 2 + 1].append((i - 2 + self.num_of_all_variables, self.linner[i - 2][5] * self.scale_factor))
      
        for i in range(1,self.num_of_points - 1):
            A[i * 2].append((i + self.num_of_all_variables - 1, self.linner[i - 1][2] * self.scale_factor))
            A[i * 2 + 1].append((i+self.num_of_all_variables - 1, self.linner[i - 1][3] * self.scale_factor))
      
        for i in range(self.num_of_points - 2):
            A[ i * 2].append((i+self.num_of_all_variables, self.linner[i][0] * self.scale_factor))
            A[ i * 2 + 1].append((i+self.num_of_all_variables, self.linner[i][1] * self.scale_factor))
      
        ind_a = 0
        A_indptr = []
        A_data = []
        A_indices = []
        for i in range(self.num_of_all_variables):
            A_indptr.append(ind_a)
            for raw_data_pair in A[i]:
                A_data.append(raw_data_pair[1])
                A_indices.append(raw_data_pair[0]) #存储每个非零数据的行索引
                ind_a += 1
        A_indptr.append(ind_a) #存储此列之前总共有多少个数据，可计算每列有几个数据
        return (A_data,A_indices,A_indptr)

    def get_bounds(self):
        box_bound = 1.0
        lower_bound = np.zeros((self.num_of_all_constraints,))
        upper_bound = np.zeros((self.num_of_all_constraints,))
        for i in range(self.num_of_points):
            if i == 0 or i == self.num_of_points-1:
                box_bound = 0
            else:
                box_bound = 0.5
            lower_bound[2 * i] = self.ref_points[i][0] - box_bound
            lower_bound[2 * i + 1] = self.ref_points[i][1] - box_bound
            upper_bound[2 * i] = self.ref_points[i][0] + box_bound
            upper_bound[2 * i + 1] = self.ref_points[i][1] + box_bound
      
        # // 松弛变量的约束
        for i in range(self.num_of_slack_variables):
            upper_bound[self.num_of_pos_variables + i] = 10e20
            lower_bound[self.num_of_pos_variables + i] = 0.0
      
        # //曲率约束
        cur_constraint_sqrt = (self.avg_len * self.curvature_constraint)**2
        for i in range(self.num_of_cur_constraints):
            upper_bound[self.num_of_var_constraints + i] = (cur_constraint_sqrt - self.linner[i][6]) * self.scale_factor
            lower_bound[self.num_of_var_constraints + i] = -1e20
      
        return lower_bound,upper_bound

    # x_i-1 + x_i+1 - 2 * x_i）^2 + (y_i-1 + y_i+1  - 2 * y_i)^2 对三个点求导数
    def CalLinearizedFemPos(self,i):
        x_pre = self.ref_points[i - 1][0]
        y_pre = self.ref_points[i - 1][1]
        x_cur = self.ref_points[i][0]
        y_cur = self.ref_points[i][1]
        x_next = self.ref_points[i + 1][0]
        y_next = self.ref_points[i + 1][1]

        dx_pre = 2 * (x_pre + x_next - 2 * x_cur)
        dy_pre = 2 * (y_pre + y_next - 2 * y_cur)
        dx_cur = -2 * 2 * (x_pre + x_next - 2 * x_cur)
        dy_cur = -2 * 2 * (y_pre + y_next - 2 * y_cur)
        dx_next = 2 * (x_pre + x_next - 2 * x_cur)
        dy_next = 2 * (y_pre + y_next - 2 * y_cur)

        linear_approx = (x_pre + x_next - 2 * x_cur) * (x_pre + x_next - 2 * x_cur) \
                                + (y_pre + y_next - 2 * y_cur) * (y_pre + y_next - 2 * y_cur)\
                                - x_pre * dx_pre - y_pre * dy_pre \
                                - x_cur * dx_cur - y_cur * dy_cur\
                                - x_next * dx_next - y_next * dy_next

        return [dx_pre,dy_pre,dx_cur,dy_cur,dx_next,dy_next,linear_approx]
