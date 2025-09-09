# %% -*- coding: utf-8 -*- 环境使用gpxpro
import os

os.environ["TMP"] = "C:\\tmp"
os.environ["TEMP"] = "C:\\tmp"
os.environ["CUPY_CACHE_DIR"] = "C:\\tmp\\cupy_cache"
import time
import datetime
import numpy as np
import pandas as pd
import cupy as cp
from numba import cuda
import math
import warnings
import gc
from numba.cuda.dispatcher import NumbaPerformanceWarning
import pickle

warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)

pd.options.mode.chained_assignment = None


# 各种函数
def is_time_between(begin_time, end_time, check_time=None):
    # 如果没有指定要检查的时间，则默认为当前时间
    check_time = check_time or datetime.datetime.now().time()
    if begin_time < end_time:
        return check_time >= begin_time and check_time <= end_time
    else:  # 跨越午夜时
        return check_time >= begin_time or check_time <= end_time


class time_record:
    def __init__(self, name=""):
        self.start_time = time.time()
        self.record = self.start_time
        self.freq = 0
        self.name = name

    def now(self):
        t = time.time()
        gap1, gap2 = t - self.start_time, t - self.record
        self.record = t
        self.freq += 1

    def time(self):
        return round(time.time() - self.start_time, 3)

    def __repr__(self):
        t = time.time()
        gap1, gap2 = t - self.start_time, t - self.record
        self.record = t
        self.freq += 1

        return "%s %d time elapse: %.3f s, %.3f s" % (self.name, self.freq, gap1, gap2)


# 1）创建N条随机价格趋势
def get_price(bond_data1, stock_data1, discount_data1, day_data1, trade_dates, rf_option, stock_change, n,
              pre_generated_random=None):
    """
    整理所需转债、正股信息，为计算转债价格准备数据，并采用蒙特卡洛方法生成价格路径。
    """
    # 1）基础数据提取
    begin_date = day_data1.index[-1]  # 当天日期
    end_date = bond_data1['到期日']  # 转债到期日期
    price0, mu, sigma, last_bps = stock_data1  # 正股当天价格、收益率均值、波动率（sigma）

    # 选取从明天到到期日的交易日期
    tradeday_list = trade_dates[(trade_dates.index > begin_date) & (trade_dates.index <= end_date)].index.tolist()
    days = len(tradeday_list)  # 模拟步数（交易日数）

    coupon = discount_data1.loc['cashflow'].dropna().tolist()
    riskfree = discount_data1.loc['riskfree'].iloc[5] / 100  # 用第6个数据作为无风险利率
    disc_r = discount_data1.loc[bond_data1['债券最新评级']].iloc[len(coupon) - 1] / 100

    # 若rf_option为True，则尝试取评级对应的风险利率，否则使用riskfree
    bond_terms = {"begin_date": begin_date,
                  "end_date": end_date,
                  "coupon": coupon,
                  "disc_r": disc_r,
                  "riskfree": discount_data1.loc[bond_data1['债券最新评级'], np.ceil(
                      (end_date - begin_date).days / 365)] / 100 if rf_option else riskfree,
                  'term': len(coupon)}

    # 2）蒙特卡洛模拟生成价格路径
    delta_t = 1 / 252.0
    sigma_annual = sigma * np.sqrt(252)
    drift = riskfree - 0.5 * sigma_annual ** 2

    # 将初始价格转换为Cupy标量
    price0_gpu = cp.float32(price0)

    # 如果预生成随机数组未提供，则内部生成标准正态随机数
    if pre_generated_random is None:
        rnd = cp.random.normal(0, 1, size=(days - 1, n), dtype=cp.float32)
    else:
        rnd = cp.array(pre_generated_random[:days - 1, :], dtype=cp.float32)

    # 计算对数收益率： 每步收益 = drift*delta_t + sigma*sqrt(delta_t)*Z
    log_returns = drift * delta_t + sigma * rnd
    # 累计对数收益率（注意需在第一行补0）
    zeros_row = cp.zeros((1, n), dtype=cp.float32)
    cum_log_returns = cp.cumsum(log_returns, axis=0)
    log_return_paths = cp.vstack([zeros_row, cum_log_returns])
    # 价格路径 = 初始价格 * exp(累计对数收益率)
    price_paths = price0_gpu * cp.exp(log_return_paths)

    # 将结果从GPU传回CPU，并构造成DataFrame，其索引为交易日列表
    price_Frame_sim = pd.DataFrame(cp.asnumpy(price_paths), index=tradeday_list)

    # 为模拟前30日数据，假设使用 day_data1 中的'正股股价'重复扩展
    price_Frame_pre30 = pd.concat([day_data1['正股股价']] * n, keys=range(n), axis=1)
    # 拼接前30日数据与模拟数据
    price_Frame = pd.concat([price_Frame_pre30, price_Frame_sim])

    # delta_Frame：示例中为原路径乘以 (1+stock_change)
    delta_Frame_sim = price_Frame_sim * (1 + stock_change)
    delta_Frame = pd.concat([price_Frame_pre30, delta_Frame_sim])

    return bond_terms, price_Frame, delta_Frame


# GPU部分代码
# get_location部分核函数
# 内核1：原始的1D threshold版本（保持高性能）
@cuda.jit
def trigger_and_shift_kernel(price, threshold, period, trigger_period, result, threshold_flag):
    """
    GPU kernel用于检查触发条件。
    threshold_flag: 如果为1表示'greater'，否则表示'less'
    """
    idx_x, idx_y = cuda.grid(2)
    # 只对合法列进行操作
    if idx_y < price.shape[1]:
        # 我们目标写入idx_x+1位置，因此只处理非最后一天
        if idx_x < price.shape[0] - 1:
            # 仅当足够的数据用于计算时才执行计算
            if idx_x >= period - 1:
                count = 0
                # 检查最近 period 天是否满足条件
                for i in range(period):
                    # 根据阈值类型判断
                    if threshold_flag == 1:
                        if price[idx_x - i, idx_y] >= threshold[idx_y]:
                            count += 1
                    else:
                        if price[idx_x - i, idx_y] < threshold[idx_y]:
                            count += 1
                if count >= trigger_period:
                    result[idx_x + 1, idx_y] = 1
                else:
                    result[idx_x + 1, idx_y] = 0
            else:
                result[idx_x + 1, idx_y] = 0


# 内核1b：2D threshold版本（仅在需要时使用）
@cuda.jit
def trigger_and_shift_kernel_v2(price, threshold_2d, period, trigger_period, result, threshold_flag):
    """
    GPU kernel用于检查触发条件，支持2D threshold矩阵。
    threshold_flag: 如果为1表示'greater'，否则表示'less'
    """
    idx_x, idx_y = cuda.grid(2)
    # 只对合法列进行操作
    if idx_y < price.shape[1]:
        # 我们目标写入idx_x+1位置，因此只处理非最后一天
        if idx_x < price.shape[0] - 1:
            # 仅当足够的数据用于计算时才执行计算
            if idx_x >= period - 1:
                count = 0
                # 检查最近 period 天是否满足条件
                for i in range(period):
                    # 根据阈值类型判断，使用2D threshold
                    if threshold_flag == 1:
                        if price[idx_x - i, idx_y] >= threshold_2d[idx_x - i, idx_y]:
                            count += 1
                    else:
                        if price[idx_x - i, idx_y] < threshold_2d[idx_x - i, idx_y]:
                            count += 1
                if count >= trigger_period:
                    result[idx_x + 1, idx_y] = 1
                else:
                    result[idx_x + 1, idx_y] = 0
            else:
                result[idx_x + 1, idx_y] = 0


# 内核2：将GPU上存储的矩阵中低于某一行索引的所有值置0
@cuda.jit
def clear_rows_kernel(matrix, cutoff_row):
    """
    将matrix中行索引小于cutoff_row的所有元素置为0
    """
    idx_x, idx_y = cuda.grid(2)
    if idx_x < cutoff_row and idx_y < matrix.shape[1]:
        matrix[idx_x, idx_y] = 0


# 新增内核：清除指定范围的行
@cuda.jit
def clear_range_kernel(matrix, start_row, end_row):
    """
    将matrix中行索引在[start_row, end_row)范围内的所有元素置为0
    """
    idx_x, idx_y = cuda.grid(2)
    if start_row <= idx_x < end_row and idx_y < matrix.shape[1]:
        matrix[idx_x, idx_y] = 0


# 内核3：信号抑制处理：对于每一列，若发现信号（值==1）则将接下来 window 天内的数据全部置 0
@cuda.jit
def remove_signals_in_window_kernel(judge_call, window, n_rows, n_cols):
    """
    每个线程处理 judge_call 某一列数据。
    当在某一行检测到信号（值==1）时，将接下来的 window 天内所有信号置为 0，
    然后直接跳过这 window 天继续扫描。
    """
    # 每个线程负责处理一个列索引
    col = cuda.grid(1)
    if col < n_cols:
        i = 0
        while i < n_rows:
            if judge_call[i, col] == 1:
                # 找到信号后计算结束位置
                end = i + window + 1  # 压制区间为接下来的 window 天（不包含当前行）
                if end > n_rows:
                    end = n_rows
                # 将接下来 window 天内的信号全部置0
                for j in range(i + 1, end):
                    judge_call[j, col] = 0
                # 跳过这些天
                i += window + 1
            else:
                i += 1


# 内核4：将结果矩阵多分配的一行去掉，即拷贝前 n_rows 行到新的设备数组中
@cuda.jit
def copy_trim_kernel(src, dst, n_rows):
    i, j = cuda.grid(2)
    if i < n_rows and j < src.shape[1]:
        dst[i, j] = src[i, j]


# 内核6：分离各类型事件（赎回/回售、下修、到期）
@cuda.jit
def split_judge_event_kernel(d_judge_call, d_judge_put, d_judge_reset, judge_random1_gpu, judge_random2_gpu,
                             judge_random3_gpu,
                             d_call_location, d_put_location, d_reset_location, d_end_location, n_rows, n_cols):
    """
    对于每一列（每个路径），根据输入的 judge 信号和随机矩阵，
    计算动作并输出事件位置矩阵。
    """
    col = cuda.grid(1)
    if col < n_cols:
        # 采用 n_rows 作为未触发的默认"无穷"
        tip_cp = n_rows
        tip_reset = n_rows
        cp_type = 0  # 1 表示 call，2 表示 put

        # 预先将整列输出置0
        for i in range(n_rows):
            d_call_location[i, col] = 0
            d_put_location[i, col] = 0
            d_reset_location[i, col] = 0
            d_end_location[i, col] = 0

        # 扫描每一行，判断各动作触发情况
        for i in range(n_rows):
            # 依据输入信号与随机数，判断该行是否触发各动作
            call_flag = 0
            put_flag = 0
            reset_flag = 0

            if d_judge_call[i, col] == 1:
                if judge_random1_gpu[i, col] == 1:
                    call_flag = 1
            if d_judge_put[i, col] == 1:
                if judge_random3_gpu[i, col] == 1:
                    put_flag = 1
            if d_judge_reset[i, col] == 1:
                if judge_random2_gpu[i, col] == 1:
                    reset_flag = 1

            # 更新 cp（call/put）最早触发行（若多个同时触发，只记第一次）
            if (call_flag == 1 or put_flag == 1) and i < tip_cp:
                tip_cp = i
                if call_flag == 1:
                    cp_type = 1
                else:
                    cp_type = 2

            # 更新 reset 最早触发行
            if reset_flag == 1 and i < tip_reset:
                tip_reset = i

        # 根据扫描结果决定输出
        if tip_cp == n_rows and tip_reset == n_rows:
            # 无任何事件：到期事件，置于最后一行
            d_end_location[n_rows - 1, col] = 1
        elif tip_cp <= tip_reset:
            # cp 事件（赎回/回售）首先发生
            if cp_type == 1:
                d_call_location[tip_cp, col] = 1
            else:
                d_put_location[tip_cp, col] = 1
        else:
            # reset 事件先发生
            d_reset_location[tip_reset, col] = 1


# get_value部分核函数
@cuda.jit
def compute_call_value_kernel(price, conv_price, call_loc, riskfree, coupon, term, call_value_numYears,
                              int_value_numPtmYears, year_after_valuedate, call_value_out,d_coupon_precise):
    """
    计算赎回价值的GPU kernel
    """
    j = cuda.grid(1)
    n_time = price.shape[0]
    if j < price.shape[1]:
        # 1. 寻找第一个触发赎回的日子
        red_idx = -1
        for i in range(n_time):
            if call_loc[i, j] == 1:
                red_idx = i
                break
        # 如果没有赎回事件，则输出0.0
        if red_idx == -1:
            call_value_out[j] = 0.0
        else:
            # 2. 计算转换价值部分
            p = price[red_idx, j]
            cp_val = conv_price[j]
            years = call_value_numYears[j]
            # 计算无风险折现因子，使用浮点幂函数
            disc_conv = math.pow(1.0 + riskfree, years)
            conv_value = p * (100.0 / cp_val) / disc_conv

            # 3. 计算票息现值部分
            T_toend = int_value_numPtmYears[j]
            if T_toend > term:
                T_toend = term
            T = term - T_toend
            coupon_pv = 0.0
            # 对于每一期票息支付 t=1,...,term：
            for t in range(1, term + 1):
                t_float = float(t)
                # 条件1：只计 valuation 日之后的票息
                # 条件2：仅计赎回日前的票息，即 t <= T
                if d_coupon_precise[t-1] and (t_float < T):
                    if t == term:
                        pay = coupon[t - 1] - 100.0  # 对于赎回情形，不太可能拿到最后一期的利息
                    else:
                        pay = coupon[t - 1]
                    # 票息支付的折现期： T - (term - t)
                    discount_exponent = t - year_after_valuedate
                    coupon_pv += pay / math.pow(1.0 + riskfree, discount_exponent)

            # 将转换价值和票息现值相加得到转债赎回现值
            call_value_out[j] = conv_value + coupon_pv


@cuda.jit
def compute_put_value_kernel(put_loc, coupon, term, put_value_numYears, int_value_numPtmYears,
                             year_after_valuedate, riskfree, put_value_out, d_coupon_precise):
    j = cuda.grid(1)  # 每个线程处理一支转债（列）
    n_time = put_loc.shape[0]
    if j < put_loc.shape[1]:
        # 1. 扫描时间维度，寻找该支转债第一个触发回售的时点 red_idx
        red_idx = -1
        for i in range(n_time):
            if put_loc[i, j] == 1:
                red_idx = i
                break
        if red_idx == -1:
            put_value_out[j] = 0.0
        else:
            # 2. 计算回售当日现金流部分（part1）
            T_toend = int_value_numPtmYears[j]
            # 在票息计划中构造 leftYTM 向量：leftYTM[t] = t + (T_toend – term) （t 从1开始）
            # 找到第一个使 leftYTM >= 0 的票息期数 t_put（1-indexed）
            t_put = term  # 默认取最后一期
            for t in range(1, term + 1):
                # 注意：t为1,2,...,term
                leftYTM = t + T_toend - term
                if leftYTM >= 0:
                    t_put = t
                    break
            # 此时，对应票息现金流在 t_put 期：
            # 计算"应计利息"： accrued = 1 – leftYTM_at_t_put
            left_at_t_put = t_put + T_toend - term
            accrued = 1.0 - left_at_t_put
            # 调整该期票息：若 t_put == term，则本期票息调整为 coupon[t_put-1] - 100，否则取 coupon[t_put-1]
            cf = coupon[t_put - 1]
            if t_put == term:
                cf = cf - 100.0
            # 回售当日现金流：面值100加上当期应计利息部分
            value_at_put = cf * accrued + 100.0
            # 贴现回估值日，贴现年数由 put_value_numYears[j] 给出
            disc_factor1 = math.pow(1.0 + riskfree, put_value_numYears[j])
            part1 = value_at_put / disc_factor1

            # 3. 计算回售前已收到票息部分（part2）
            part2 = 0.0
            # 对于 t 从 1 到 t_put - 1（即在回售事件发生前支付的票息）
            for t in range(1, t_put):
                # 仅计入估值日之后支付的票息，条件： t > year_after_valuedate
                if d_coupon_precise[t-1]:
                    discount_exp = float(t) - year_after_valuedate
                    disc = math.pow(1.0 + riskfree, discount_exp)
                    part2 += coupon[t - 1] / disc

            put_value_out[j] = part1 + part2


@cuda.jit
def compute_end_value_kernel(price, conv_price, end_loc, riskfree, coupon, term, end_value_numPtmYears, end_CF,
                             year_after_valuedate, end_value_out, coupon_precise):
    '''
    计算到期价值的GPU kernel
    '''
    j = cuda.grid(1)
    n_time = price.shape[0]
    if j < end_loc.shape[1]:
        max_index = n_time - 1
        max_price = price[max_index, j]
        if max_index == -1:
            # 若无事件，则输出0
            end_value_out[j] = 0.0
            return
        conv_val = conv_price[j]
        call_years = end_value_numPtmYears
        disc_factor_call = math.pow(1.0 + riskfree, call_years)
        endCall_value = max_price * (100.0 / conv_val) / disc_factor_call

        # ② 计算到期还本付息价值（endPut_value）
        put_years = end_value_numPtmYears
        disc_factor_put = math.pow(1.0 + riskfree, put_years)
        endPut_value = end_CF / disc_factor_put

        # 取两者较大值
        base_value = endCall_value
        if endPut_value > base_value:
            base_value = endPut_value

        # ③ 计算到期前已获得票息现值（注意：最后一期票息不计）
        int_coup = 0.0
        # 循环 t=1,...,term-1（最后一期票息在第一部分中已计）
        for t in range(1, term):
            t_float = float(t)
            if coupon_precise[t-1]:
                disc = math.pow(1.0 + riskfree, t_float - year_after_valuedate)
                int_coup += coupon[t - 1] / disc
        end_value_out[j] = base_value + int_coup


def combined_gpu_processing(price_array, threshold_call, threshold_put, threshold_reset, call_period, put_period,
                            reset_period, call_trigger_period, put_trigger_period, reset_trigger_period, call_start_idx,
                            put_start_idx, reset_start_idx, call_cool_idx, reset_cool_idx, judge_random1, judge_random2,
                            judge_random3, window, threads_per_block_1d, threads_per_block_2d, freq=1, day_data1=None):
    """
    修改版的GPU处理函数，条件性地选择1D或2D threshold以优化性能
    """
    price_gpu = cuda.to_device(price_array.astype(np.float32))
    n_rows, n_cols = np.int32(price_array.shape)

    # 准备内核的grid和block
    blocks_per_grid_x = (price_array.shape[0] + threads_per_block_2d[0] - 1) // threads_per_block_2d[0]
    blocks_per_grid_y = (price_array.shape[1] + threads_per_block_2d[1] - 1) // threads_per_block_2d[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    # ② 为三种事件分别分配结果数组（多一行用于 shift）
    d_result_call = cuda.to_device(np.zeros((n_rows + 1, n_cols), dtype=np.int32))
    d_result_put = cuda.to_device(np.zeros((n_rows + 1, n_cols), dtype=np.int32))
    d_result_reset = cuda.to_device(np.zeros((n_rows + 1, n_cols), dtype=np.int32))

    # 条件性地选择1D或2D threshold
    if freq == 1 and day_data1 is not None and day_data1['转债转股价'].nunique(dropna=True)>1:
        # 如果最近30天有转股价变动，且是第一次执行get_location：则使用2D threshold
        # 为call准备2D threshold
        threshold_call_2d = np.tile(threshold_call.astype(np.float32), (n_rows, 1))
        for i in range(min(30, n_rows)):
            if i < len(day_data1):
                threshold_call_2d[i, :] = day_data1['赎回触发价'].iloc[i]
        threshold_call_gpu = cuda.to_device(threshold_call_2d)

        # 为put准备2D threshold
        threshold_put_2d = np.tile(threshold_put.astype(np.float32), (n_rows, 1))
        for i in range(min(30, n_rows)):
            if i < len(day_data1):
                threshold_put_2d[i, :] = day_data1['回售触发价'].iloc[i]
        threshold_put_gpu = cuda.to_device(threshold_put_2d)

        # 为reset准备2D threshold
        threshold_reset_2d = np.tile(threshold_reset.astype(np.float32), (n_rows, 1))
        for i in range(min(30, n_rows)):
            if i < len(day_data1):
                # threshold_reset_2d[i, :] = day_data1['下修触发价'].iloc[i]
                threshold_reset_2d[i, :] = day_data1['回售触发价'].iloc[i]  #注意，这里采用的依然是不触发回售则不触发下修的设定
        threshold_reset_gpu = cuda.to_device(threshold_reset_2d)

        # 使用2D版本的kernel
        trigger_and_shift_kernel_v2[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_call_gpu, call_period, call_trigger_period, d_result_call, 1
        )
        trigger_and_shift_kernel_v2[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_put_gpu, put_period, put_trigger_period, d_result_put, 0
        )
        trigger_and_shift_kernel_v2[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_reset_gpu, reset_period, reset_trigger_period, d_result_reset, 0
        )
    else:
        # 非第一次执行：使用1D threshold（性能更好）
        threshold_call_gpu = cuda.to_device(threshold_call.astype(np.float32))
        threshold_put_gpu = cuda.to_device(threshold_put.astype(np.float32))
        threshold_reset_gpu = cuda.to_device(threshold_reset.astype(np.float32))

        # 使用原来的1D版本kernel
        trigger_and_shift_kernel[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_call_gpu, call_period, call_trigger_period, d_result_call, 1
        )
        trigger_and_shift_kernel[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_put_gpu, put_period, put_trigger_period, d_result_put, 0
        )
        trigger_and_shift_kernel[blocks_per_grid, threads_per_block_2d](
            price_gpu, threshold_reset_gpu, reset_period, reset_trigger_period, d_result_reset, 0
        )

    cuda.synchronize()

    # ③对三种信号矩阵执行"清零"操作（把 start_idx之前以及冷却期之内的行置0）和窗口抑制
    clear_rows_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_start_idx)
    clear_rows_kernel[blocks_per_grid, threads_per_block_2d](d_result_put, put_start_idx)
    clear_rows_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_start_idx)
    cuda.synchronize()

    clear_rows_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_cool_idx)
    clear_rows_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_cool_idx)
    cuda.synchronize()

    # 新增：清除冷却期后的计算窗口
    # 对于call，清除[call_start_idx+1, call_start_idx+1+call_trigger_period)
    # if call_start_idx + 1 < n_rows:
    #     end_idx_call = min(call_start_idx + 1 + call_trigger_period, n_rows)
    #     clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_start_idx + 1, end_idx_call)
    #
    # # 对于put，清除[put_start_idx+1, put_start_idx+1+put_trigger_period)
    # if put_start_idx + 1 < n_rows:
    #     end_idx_put = min(put_start_idx + 1 + put_trigger_period, n_rows)
    #     clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_put, put_start_idx + 1, end_idx_put)
    #
    # # 对于reset，清除[reset_start_idx+1, reset_start_idx+1+reset_trigger_period)
    # if reset_start_idx + 1 < n_rows:
    #     end_idx_reset = min(reset_start_idx + 1 + reset_trigger_period, n_rows)
    #     clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_start_idx + 1, end_idx_reset)
    #
    # # 对于冷却期后的窗口清除
    # if call_cool_idx + 1 < n_rows:
    #     end_idx_call_cool = min(call_cool_idx + 1 + call_trigger_period, n_rows)
    #     clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_cool_idx + 1, end_idx_call_cool)
    #
    # if reset_cool_idx + 1 < n_rows:
    #     end_idx_reset_cool = min(reset_cool_idx + 1 + reset_trigger_period, n_rows)
    #     clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_cool_idx + 1,
    #                                                               end_idx_reset_cool)
    # 似乎不用应该+1
    if call_start_idx  < n_rows:
        end_idx_call = min(call_start_idx  + call_trigger_period, n_rows)
        clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_start_idx , end_idx_call)

    # 对于put，清除[put_start_idx, put_start_idx+put_trigger_period)
    if put_start_idx  < n_rows:
        end_idx_put = min(put_start_idx  + put_trigger_period, n_rows)
        clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_put, put_start_idx , end_idx_put)

    # 对于reset，清除[reset_start_idx, reset_start_idx+reset_trigger_period)
    if reset_start_idx  < n_rows:
        end_idx_reset = min(reset_start_idx  + reset_trigger_period, n_rows)
        clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_start_idx , end_idx_reset)

    # 对于冷却期后的窗口清除
    if call_cool_idx  < n_rows:
        end_idx_call_cool = min(call_cool_idx  + call_trigger_period, n_rows)
        clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, call_cool_idx , end_idx_call_cool)

    if reset_cool_idx  < n_rows:
        end_idx_reset_cool = min(reset_cool_idx  + reset_trigger_period, n_rows)
        clear_range_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, reset_cool_idx ,
                                                                  end_idx_reset_cool)
    cuda.synchronize()

    # 由于内核1结果比原始数据多出一行，此处抑制计算在除去最后一行的数据上进行（即前 n_rows 行）
    blockspergrid_1d = (n_cols + threads_per_block_1d - 1) // threads_per_block_1d
    remove_signals_in_window_kernel[blockspergrid_1d, threads_per_block_1d](
        d_result_call, window, n_rows + 1, n_cols
    )
    remove_signals_in_window_kernel[blockspergrid_1d, threads_per_block_1d](
        d_result_put, window, n_rows + 1, n_cols
    )
    remove_signals_in_window_kernel[blockspergrid_1d, threads_per_block_1d](
        d_result_reset, window, n_rows + 1, n_cols
    )
    cuda.synchronize()

    # ④ 裁剪掉多余的一行，得到最终 judge 信号矩阵，拷贝前 n_rows 行到新的设备数组中
    d_judge_call_final = cuda.device_array((n_rows, n_cols), dtype=np.int32)
    d_judge_put_final = cuda.device_array((n_rows, n_cols), dtype=np.int32)
    d_judge_reset_final = cuda.device_array((n_rows, n_cols), dtype=np.int32)
    copy_trim_kernel[blocks_per_grid, threads_per_block_2d](d_result_call, d_judge_call_final, n_rows)
    copy_trim_kernel[blocks_per_grid, threads_per_block_2d](d_result_put, d_judge_put_final, n_rows)
    copy_trim_kernel[blocks_per_grid, threads_per_block_2d](d_result_reset, d_judge_reset_final, n_rows)
    cuda.synchronize()

    # ⑤ 在CPU上生成随机数组，然后传到GPU
    judge_random1_gpu = cuda.to_device(judge_random1.values)
    judge_random2_gpu = cuda.to_device(judge_random2.values)
    judge_random3_gpu = cuda.to_device(judge_random3.values)

    # ⑥ 为事件分解的结果分配输出数组（全部初始化为0）
    d_call_location = cuda.to_device(np.zeros((n_rows, n_cols), dtype=np.int32))
    d_put_location = cuda.to_device(np.zeros((n_rows, n_cols), dtype=np.int32))
    d_reset_location = cuda.to_device(np.zeros((n_rows, n_cols), dtype=np.int32))
    d_end_location = cuda.to_device(np.zeros((n_rows, n_cols), dtype=np.int32))
    split_judge_event_kernel[blockspergrid_1d, threads_per_block_1d](
        d_judge_call_final, d_judge_put_final, d_judge_reset_final, judge_random1_gpu, judge_random2_gpu,
        judge_random3_gpu,
        d_call_location, d_put_location, d_reset_location, d_end_location,
        n_rows, n_cols
    )
    cuda.synchronize()

    # ⑦ 将结果从GPU拷贝回主机，并整合成DataFrame，同时保留原有index和columns
    call_location_result = d_call_location.copy_to_host()
    put_location_result = d_put_location.copy_to_host()
    reset_location_result = d_reset_location.copy_to_host()
    end_location_result = d_end_location.copy_to_host()

    # 清理设备变量（可选，依赖回收机制）
    del price_gpu, d_result_call, d_result_put, d_result_reset, d_judge_call_final, d_judge_put_final, \
        d_judge_reset_final, d_call_location, d_put_location, d_reset_location, d_end_location

    return call_location_result, put_location_result, reset_location_result, end_location_result


def get_location(price_mat0, conv_mat0, call_ratio, call_start_time, call_cool_time, call_period, call_trigger_period,
                 window,threads_per_block_1d, threads_per_block_2d, put_ratio=None, put_start_time=None, put_period=None,
                 put_trigger_period=None, reset_ratio=None, reset_start_time=None, reset_cool_time=None,
                 reset_period=None,reset_trigger_period=None, judge_random1=None, judge_random2=None, judge_random3=None,
                 freq=1,day_data1=None):
    """
    修改版的get_location函数，增加freq和day_data1参数
    """
    call_mat1 = conv_mat0 * call_ratio
    put_mat1 = conv_mat0 * put_ratio
    reset_mat1 = conv_mat0 * reset_ratio

    # 计算各种日期对应的整数索引
    if price_mat0.index[0] > call_start_time:
        call_start_idx = 0
    else:
        call_start_idx = price_mat0.index.get_indexer([call_start_time], method='bfill')[0]
    call_start_idx = np.int32(call_start_idx)

    if put_start_time is pd.NaT:  # 如果没有回售条款，通过put_start_idx的设置移除所有put信号
        put_start_idx = np.int32(len(price_mat0.index))
    else:
        if price_mat0.index[0] > put_start_time:
            put_start_idx = 0
        else:
            put_start_idx = price_mat0.index.get_indexer([put_start_time], method='bfill')[0]
            put_start_idx = np.int32(put_start_idx)

    if reset_start_time is pd.NaT:  # 如果没有回售条款，且不回售就不下修，通过reset_start_idx的设置移除所有reset信号
        reset_start_idx = np.int32(len(price_mat0.index))
    else:
        if price_mat0.index[0] > reset_start_time:
            reset_start_idx = 0
        else:
            reset_start_idx = price_mat0.index.get_indexer([reset_start_time], method='bfill')[0]
            reset_start_idx = np.int32(reset_start_idx)

    # 考虑冷却期
    if price_mat0.index[0] > call_cool_time:
        call_cool_idx = 0
    else:
        call_cool_idx = price_mat0.index.get_indexer([call_cool_time], method='bfill')[0]
    call_cool_idx = np.int32(call_cool_idx)

    if price_mat0.index[0] > reset_cool_time:
        reset_cool_idx = 0
    else:
        reset_cool_idx = price_mat0.index.get_indexer([reset_cool_time], method='bfill')[0]
    reset_cool_idx = np.int32(reset_cool_idx)

    call_location, put_location, reset_location, end_location = combined_gpu_processing(
        price_mat0.values,call_mat1.values,put_mat1.values,reset_mat1.values,call_period,put_period,reset_period,
        call_trigger_period,put_trigger_period,reset_trigger_period,call_start_idx,put_start_idx,reset_start_idx,
        call_cool_idx,reset_cool_idx,judge_random1,judge_random2,judge_random3,window,threads_per_block_1d,
        threads_per_block_2d,freq,day_data1
    )

    call_location = pd.DataFrame(call_location, index=price_mat0.index, columns=price_mat0.columns)
    call_location = call_location.loc[:, call_location.sum() != 0]
    put_location = pd.DataFrame(put_location, index=price_mat0.index, columns=price_mat0.columns)
    put_location = put_location.loc[:, put_location.sum() != 0]
    reset_location = pd.DataFrame(reset_location, index=price_mat0.index, columns=price_mat0.columns)
    reset_location = reset_location.loc[:, reset_location.sum() != 0]
    end_location = pd.DataFrame(end_location, index=price_mat0.index, columns=price_mat0.columns)
    end_location = end_location.loc[:, end_location.sum() != 0]

    return call_location, put_location, reset_location, end_location


# get_value部分函数
def compute_value_gpu(price_mat0, conv_mat0, call_location, put_location, end_location, riskfree, coupon, term,
                      bond_data1, last_coupon, threads_per_block_1d):
    """
    GPU版本的价值计算函数
    """
    # 根据 call_location 的列进行数据过滤（确保各矩阵列对齐）
    # ---------------------------
    # 赎回情形（call）计算
    # ---------------------------
    year_after_valuedate = np.float32((call_location.index[29] - bond_data1.loc['起息日']).days / 365.2425)
    coupon = np.asarray(coupon, dtype=np.float32)
    d_coupon = cuda.to_device(coupon)
    riskfree_filtered = np.float32(riskfree)
    if (call_location is not None) and (not call_location.empty):
        active_cols_call = call_location.columns
        price_filtered = price_mat0[active_cols_call].values.astype(np.float32)
        conv_filtered = conv_mat0[active_cols_call].values.astype(np.float32)
        call_loc_filtered = call_location.values.astype(np.int32)
        # 如果 riskfree 是 Series，也过滤相应的列，为以后不同路径用不同riskfree的扩展做准备，目前的riskfree是一个常数
        if isinstance(riskfree, pd.Series):
            riskfree_filtered = riskfree.loc[active_cols_call].values.astype(np.float32)
        else:
            riskfree_filtered = np.float32(riskfree)
        call_value_numYears = ((call_location.idxmax() - call_location.index[29]).dt.days / 365.2425).values.astype(
            np.float32)
        int_value_numPtmYears_call = (
                (call_location.index[-1] - call_location.idxmax()).dt.days / 365.2425).values.astype(np.float32)

        # 增加对票息发放与否的精准判定
        start_date = bond_data1.loc['起息日']
        valuation_date = call_location.index[29]
        coupon_dates = [start_date + pd.DateOffset(years=i) for i in range(1, term + 1)]
        coupon_precise = [valuation_date < coupon_date for coupon_date in coupon_dates]

        n_time_call, n_bonds_call = price_filtered.shape
        call_value = np.zeros(n_bonds_call, dtype=np.float32)
        # 将数据传入 GPU
        d_price = cuda.to_device(price_filtered)
        d_conv = cuda.to_device(conv_filtered)
        d_call_loc = cuda.to_device(call_loc_filtered)
        d_call_value_numYears = cuda.to_device(call_value_numYears)
        d_int_value_numPtmYears_call = cuda.to_device(int_value_numPtmYears_call)
        d_call_value = cuda.to_device(call_value)
        d_coupon_precise = cuda.to_device(coupon_precise)

        # 设置每个线程处理一支转债
        blocks_per_grid = (n_bonds_call + threads_per_block_1d - 1) // threads_per_block_1d

        compute_call_value_kernel[blocks_per_grid, threads_per_block_1d](
            d_price, d_conv, d_call_loc, riskfree_filtered, d_coupon, term, d_call_value_numYears,
            d_int_value_numPtmYears_call, year_after_valuedate, d_call_value,d_coupon_precise
        )
        cuda.synchronize()
        call_value = d_call_value.copy_to_host()
    else:
        call_value = pd.Series()
    # ---------------------------
    # 回售情形（put）计算
    # ---------------------------
    if (put_location is not None) and (not put_location.empty):
        active_cols_put = put_location.columns
        put_loc_filtered = put_location[active_cols_put].values.astype(np.int32)
        put_value_numYears = (
                (put_location.idxmax() - put_location.index[29]).dt.days / 365.2425).values.astype(
            np.float32)
        int_value_numPtmYears_put = (
                (put_location.index[-1] - put_location.idxmax()).dt.days / 365.2425).values.astype(
            np.float32)
        if isinstance(riskfree, pd.Series):  # 为以后不同情形下用不同的riskfree扩展做预留
            rf_array = riskfree.loc[active_cols_put].values.astype(np.float32)
            riskfree_filtered_put = np.float32(rf_array[0])
        else:
            riskfree_filtered_put = np.float32(riskfree)
        # coupon_arr = np.asarray(coupon, dtype=np.float32)

        # 增加对票息发放与否的精准判定
        start_date = bond_data1.loc['起息日']
        valuation_date = call_location.index[29]
        coupon_dates = [start_date + pd.DateOffset(years=i) for i in range(1, term + 1)]
        coupon_precise = [valuation_date < coupon_date for coupon_date in coupon_dates]

        n_time_put, n_bonds_put = put_loc_filtered.shape
        put_value = np.zeros(n_bonds_put, dtype=np.float32)

        d_put_loc = cuda.to_device(put_loc_filtered)
        d_put_value_numYears = cuda.to_device(put_value_numYears)
        d_int_value_numPtmYears_put = cuda.to_device(int_value_numPtmYears_put)
        d_put_value = cuda.to_device(put_value)
        d_coupon_precise = cuda.to_device(coupon_precise)

        blocks_per_grid = (n_bonds_put + threads_per_block_1d - 1) // threads_per_block_1d

        compute_put_value_kernel[blocks_per_grid, threads_per_block_1d](
            d_put_loc, d_coupon, term, d_put_value_numYears, d_int_value_numPtmYears_put,
            year_after_valuedate, riskfree_filtered_put, d_put_value,d_coupon_precise
        )
        cuda.synchronize()
        put_value = d_put_value.copy_to_host()
    else:
        put_value = pd.Series()
    # ---------------------------
    # 到期情形（end）计算
    # ---------------------------
    if (end_location is not None) and (not end_location.empty):
        active_cols_end = end_location.columns
        price_end_filtered = price_mat0[active_cols_end].values.astype(np.float32)
        conv_end_filtered = conv_mat0[active_cols_end].values.astype(np.float32)
        end_loc_filtered = end_location[active_cols_end].values.astype(np.int32)
        # endCall_value_numYears = ((end_location.idxmax() - end_location.index[29]).dt.days / 365.2425
        #                           ).values.astype(np.float32)
        end_value_numPtmYears = np.float32((end_location.index[-1] - end_location.index[29]).days / 365.2425)
        if last_coupon.loc[bond_data1['转债代码'], '到期赎回价'] != 0:
            end_CF = last_coupon.loc[bond_data1['转债代码'], '到期赎回价']
        else:
            end_CF = coupon[-1]
        end_CF = np.float32(end_CF)

        # 增加对票息发放与否的精准判定
        start_date = bond_data1.loc['起息日']
        valuation_date = call_location.index[29]
        coupon_dates = [start_date + pd.DateOffset(years=i) for i in range(1, term + 1)]
        coupon_precise = [valuation_date < coupon_date for coupon_date in coupon_dates]

        n_time_end, n_bonds_end = price_end_filtered.shape
        end_value = np.zeros(n_bonds_end, dtype=np.float32)

        d_price_end = cuda.to_device(price_end_filtered)
        d_conv_end = cuda.to_device(conv_end_filtered)
        d_end_loc = cuda.to_device(end_loc_filtered)
        d_end_value = cuda.to_device(end_value)
        d_coupon_precise = cuda.to_device(coupon_precise)

        blocks_per_grid = (n_bonds_end + threads_per_block_1d - 1) // threads_per_block_1d

        compute_end_value_kernel[blocks_per_grid, threads_per_block_1d](
            d_price_end, d_conv_end, d_end_loc, riskfree_filtered, d_coupon, term,
            end_value_numPtmYears, end_CF, year_after_valuedate, d_end_value,d_coupon_precise
        )
        cuda.synchronize()
        end_value = d_end_value.copy_to_host()
        end_value = pd.Series(end_value, index=active_cols_end)
    else:
        end_value = pd.Series()

    return call_value, put_value, end_value


def get_value(price_mat0, conv_mat0, riskfree, call_location, put_location, end_location, coupon, term, bond_data1,
              last_coupon, threads_per_block_1d):
    """
    获得本次循环中，分类出来的赎回、回售和到期的价值
    """
    call_value_gpu, put_value_gpu, end_value_gpu = \
        compute_value_gpu(price_mat0, conv_mat0, call_location, put_location, end_location, riskfree, coupon, term,
                          bond_data1, last_coupon, threads_per_block_1d)
    call_value = pd.Series(data=call_value_gpu, index=call_location.columns)
    put_value = pd.Series(data=put_value_gpu, index=put_location.columns)
    end_value = pd.Series(data=end_value_gpu, index=end_location.columns)
    new_value_result = pd.concat(
        [call_value.to_frame('call'), put_value.to_frame('put'), end_value.to_frame('end')]).stack().reset_index()
    new_value_result.columns = ['价格序列', '到期类型', '价值']

    return new_value_result, call_value, put_value, end_value


def get_result_delta(bond_data1, stock_data1, bond_terms, price_Frame, last_coupon, judge_random1, judge_random2,
                     judge_random3, resetprice_threshold, window, threads_per_block_1d, threads_per_block_2d,
                     day_data1):
    """
    修改版的get_result_delta函数，增加day_data1参数
    """
    # *** 0）初始化
    t0, freq, value_result = time_record("总回测"), 1, pd.DataFrame()

    call_period = np.int32(0 if np.isnan(bond_data1.loc["赎回触发最大时间区间"]) else bond_data1.loc["赎回触发最大时间区间"])
    call_trigger_period = np.int32(0 if np.isnan(bond_data1.loc["赎回触发时间区间"]) else bond_data1.loc["赎回触发时间区间"])
    call_ratio = np.float32(bond_data1.loc["赎回触发比例"] / 100)  # 赎回触发比例
    call_start_time = bond_data1.loc["条件赎回开始日"]
    call_cool_time = pd.to_datetime(str(bond_data1.loc['赎回重启日']))

    put_period = np.int32(0 if np.isnan(bond_data1.loc["回售触发最大时间区间"]) else bond_data1.loc["回售触发最大时间区间"])
    put_trigger_period = np.int32(0 if np.isnan(bond_data1.loc["回售触发时间区间"]) else bond_data1.loc["回售触发时间区间"])
    put_ratio = np.float32(bond_data1.loc["回售触发比例"] / 100)  # 回售触发比例
    put_start_time = bond_data1.loc["条件回售开始日"]  # 回售开始时间

    reset_period = np.int32(0 if np.isnan(bond_data1.loc["重设触发最大时间区间"]) else bond_data1.loc["重设触发最大时间区间"])
    reset_trigger_period = np.int32(0 if np.isnan(bond_data1.loc["重设触发时间区间"]) else bond_data1.loc["重设触发时间区间"])
    reset_ratio = np.float32(bond_data1.loc["触发比例"] / 100)  # 赎回触发比例
    reset_start_time = bond_data1.loc["下修起始日"]
    reset_cool_time = pd.to_datetime(str(bond_data1.loc['下修重启日']))

    begin_date, end_date, coupon, disc_r, riskfree, term = bond_terms.values()

    price_mat1 = price_Frame.copy()

    # 获得过去30天的条款数据
    conv_bar = bond_data1['转股价格']
    conv_mat1 = pd.Series(np.asarray(conv_bar, dtype=np.float32), index=price_mat1.columns.astype(float))

    # 复刻不回售即不下修的情形
    call_location, put_location, reset_location, end_location = \
        get_location(price_mat1, conv_mat1, call_ratio, call_start_time, call_cool_time, call_period,
                     call_trigger_period, window, threads_per_block_1d, threads_per_block_2d, put_ratio, put_start_time,
                     put_period, put_trigger_period, put_ratio, put_start_time, reset_cool_time, put_period,
                     put_trigger_period, judge_random1, judge_random2, judge_random3, freq, day_data1)

    new_value_result, call_value, put_value, end_value = \
        get_value(price_mat1, conv_mat1, riskfree, call_location, put_location, end_location, coupon, term,
                  bond_data1, last_coupon, threads_per_block_1d)
    value_result = pd.concat([value_result, new_value_result])

    # 步骤二：将赎回、回售的剔除，将下修30天前的剔除
    t1 = time_record("整体循环")
    new_price_mat1 = price_mat1.copy()
    while reset_location.max().sum() > 0:
        freq += 1
        new_price_mat1 = new_price_mat1[reset_location.columns.tolist()]
        judge_random1 = judge_random1[reset_location.columns.tolist()]
        judge_random2 = judge_random2[reset_location.columns.tolist()]
        judge_random3 = judge_random3[reset_location.columns.tolist()]

        t2 = time_record("单次循环")
        reset_location1 = reset_location.shift(-1).fillna(0)  # 下修价格1：下修前一天的价格
        reset_location2 = reset_location.shift(-20).replace(0.0, np.nan).fillna(
            method='ffill') + reset_location1.replace(0.0, np.nan).fillna(method='bfill')  # 下修价格2：下修前30-前1天的价格均值
        reset_location2 = reset_location2.fillna(0) / 2
        conv_mat2 = (reset_location1 * new_price_mat1).replace(0, np.nan).max()
        conv_mat3 = (reset_location2 * new_price_mat1).replace(0, np.nan).mean()
        if '净资产' in bond_data1.修正价格底线说明:
            conv_mat4 = pd.DataFrame({'最新每股净资产': [stock_data1.最新每股净资产]}, index=conv_mat3.index)
        else:
            conv_mat4 = pd.DataFrame({'最新每股净资产': np.nan}, index=conv_mat3.index)
        if '股票面值' in bond_data1.修正价格底线说明:
            conv_mat5 = pd.DataFrame({'最新每股净资产': [1]}, index=conv_mat3.index)
        else:
            conv_mat5 = pd.DataFrame({'最新每股净资产': np.nan}, index=conv_mat3.index)
        conv_mat2 = pd.concat([conv_mat2, conv_mat3, conv_mat4, conv_mat5], axis=1).max(
            axis=1) * resetprice_threshold  # 这里取两者的赎大值再乘以1.05，需调整
        conv_mat2.loc[conv_mat2 > conv_mat1.loc[conv_mat2.index]] = conv_bar  # 下修价格比原价格低
        conv_mat1 = conv_mat2  # 调整为新的转股价格

        # 同上
        new_price_mat1 = reset_location.replace(0.0, np.nan).fillna(method='ffill') * new_price_mat1

        # 复刻不回售即不下修的情形，非第一次freq不传day_data1
        call_location, put_location, reset_location, end_location = \
            get_location(new_price_mat1, conv_mat1, call_ratio, call_start_time, call_cool_time, call_period,
                         call_trigger_period, window, threads_per_block_1d, threads_per_block_2d, put_ratio,
                         put_start_time, put_period, put_trigger_period, put_ratio, put_start_time, reset_cool_time,
                         put_period, put_trigger_period, judge_random1, judge_random2, judge_random3, freq, None)

        new_value_result, call_value, put_value, end_value = \
            get_value(price_mat1, conv_mat1, riskfree, call_location, put_location, end_location, coupon, term,
                      bond_data1, last_coupon, threads_per_block_1d)
        value_result = pd.concat([value_result, new_value_result])
        t2.now()
        t1.now()

    t0.now()
    return value_result


# 5） 计算转债delta
def get_cb_delta(date, bond_code, stock_code, bond_data1, stock_data1, discount_data1, day_data1, trade_dates,
                 rf_option,last_coupon, n, pre_generated_random, random, resetprice_threshold, window, threads_per_block_1d,
                 threads_per_block_2d):
    try:
        T1 = time_record()
        stock_change = 0.015
        bond_terms, price_Frame, delta_Frame = get_price(
            bond_data1, stock_data1, discount_data1, day_data1,
            trade_dates, rf_option, stock_change, n, pre_generated_random)
        jud_x, jud_y = price_Frame.shape
        random2 = pd.DataFrame(random[0:jud_x, 0:jud_y],
                               index=price_Frame.index, columns=price_Frame.columns)
        judge_random1 = (random2 <= 1)  # 赎回概率
        judge_random2 = (random2 < 0.05)  # 下修概率
        judge_random3 = (random2 >= 0.5) & (random2 < 0.6)  # 回售概率，注意是3不是2
        result1 = get_result_delta(bond_data1, stock_data1, bond_terms, price_Frame, last_coupon, judge_random1,
                                   judge_random2, judge_random3, resetprice_threshold, window, threads_per_block_1d,
                                   threads_per_block_2d, day_data1)  # 传入day_data1
        result2 = get_result_delta(bond_data1, stock_data1, bond_terms, delta_Frame, last_coupon, judge_random1,
                                   judge_random2, judge_random3, resetprice_threshold, window, threads_per_block_1d,
                                   threads_per_block_2d, day_data1)  # 传入day_data1
        delta = (result2['价值'].mean() / result1['价值'].mean() - 1) / stock_change
        cb_value = pd.DataFrame({'转债代码': [bond_code],
                                 '正股代码': [stock_code],
                                 '日期': [date],
                                 '转债价值': [result1['价值'].mean()],
                                 'delta': delta})
        return cb_value
    except Exception as e:
        print(str(bond_code) + str(date) + "出现错误")
        return pd.DataFrame()
    finally:
        # 释放 Cupy 内存池缓存（注意这会释放该进程下所有 Cupy 分配的缓存）
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception as e:
            print("Cupy 释放内存错误:", e)
        # 重置当前进程中的 CUDA 上下文，释放由 Numba 分配的资源
        try:
            cuda.synchronize()  # 确保所有操作完成
            # cuda.current_context().reset()
        except Exception as e:
            print("CUDA 上下文重置错误:", e)
        # 主动触发垃圾回收
        try:
            gc.collect()
        except Exception as e:
            print(f"资源清理错误: {e}")


def main():
    # 时间参数
    os.chdir("D:\转债数据集合\转债数据\\")
    alltradedays = pd.read_excel("D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\\alltradedays.xlsx")
    alltradedays.columns = ['tradeday']
    alltradedays.sort_values(by='tradeday', inplace=True)
    alltradedays['tradeday'] = alltradedays['tradeday'].astype(str)
    alltradedays['tradeday'] = pd.to_datetime(alltradedays['tradeday'])

    print('蒙特卡洛主程序开始')
    warnings.filterwarnings('ignore')
    pd.set_option('display.max_columns', 20)

    rf_option = 1  # 1：信用债收益率，0：国债收益率

    last_coupon = pd.read_excel("D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\\last_coupon.xlsx",
                                index_col='index')

    trade_dates = pd.read_excel(r"D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\交易日.xlsx",
                                index_col=0).set_index('tradeday', drop=False)
    time_list = trade_dates.loc[cal_start_day:cal_end_day, 'tradeday'].apply(lambda a: a.strftime('%Y%m%d')).tolist()
    for date in time_list:
        print(date)
        T0 = time_record("{}当天全部转债".format(date))
        data_path = "D://转债数据集合//转债数据//{}".format(date)

        # 获取面板数据
        rf = pd.read_excel(data_path + "//可转债信息//国债收益率.xlsx", index_col=0)
        discount_rate = pd.read_excel(data_path + "//可转债信息//同等级企业债券收益率.xlsx", index_col=0)

        # 获取截面数据
        start_price = pd.read_excel(data_path + "//正股信息//正股最新交易日价格.xlsx", index_col=0)
        statistics = pd.read_excel(data_path + "//正股信息//statistics.xlsx", index_col=0)
        last_bps = pd.read_excel(data_path + "//正股信息//正股最新每股净资产.xlsx", index_col=0)
        cbdata = pd.read_excel(data_path + "//可转债信息//可转债基本信息.xlsx", index_col=0)
        cashflow = pd.read_excel(data_path + "//可转债信息//现金流.xlsx", index_col=0)
        resetdata = pd.read_excel(data_path + "//可转债信息//下修条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
        calldata = pd.read_excel(data_path + "//可转债信息//赎回条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
        putdata = pd.read_excel(data_path + "//可转债信息//回售条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
        convdata = pd.read_excel(data_path + "//可转债信息//转股条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
        trigdata = pd.read_excel(data_path + "//可转债信息//下修赎回重启日.xlsx", index_col=1).drop('Unnamed: 0', axis=1)

        # 合并正股数据
        last_bps = last_bps[['S_INFO_WINDCODE', 'S_FA_BPS']]
        last_bps.set_index('S_INFO_WINDCODE', inplace=True)
        stock_data0 = pd.concat([start_price, statistics, last_bps], axis=1)
        stock_data0.columns = ['最新价格', '收益率均值', '收益率波动', '最新每股净资产']

        # 合并转债数据，并去除空值转债
        cbdata = cbdata[~cbdata.index.duplicated(keep='first')]
        resetdata = resetdata[~resetdata.index.duplicated(keep='first')]
        calldata = calldata[~calldata.index.duplicated(keep='first')]
        putdata = putdata[~putdata.index.duplicated(keep='first')]
        convdata = convdata[~convdata.index.duplicated(keep='first')]
        trigdata = trigdata[~trigdata.index.duplicated(keep='first')]
        bond_data0 = pd.concat([cbdata, resetdata, calldata, putdata, convdata, trigdata], axis=1)

        # 获取序列数据
        day_price30 = pd.read_excel(data_path + "//正股信息//30天前股价.xlsx", index_col=0)
        day_conv30 = pd.read_excel(data_path + "//可转债信息//过去30天的转股价序列.xlsx", index_col=0)
        day_call30 = pd.read_excel(data_path + "//可转债信息//30天前赎回触发价.xlsx", index_col=0)
        day_put30 = pd.read_excel(data_path + "//可转债信息//30天前回售触发价.xlsx", index_col=0)
        day_reset30 = pd.read_excel(data_path + "//可转债信息//30天前下修触发价.xlsx", index_col=0)

        # 全局变量设置
        resetprice_threshold = 1.05  # 触发下修情形时，在两个孰大值上上乘的比例
        window = 121  # 条款信号的间歇期
        threads_per_block_1d = 512  # GPU参数设置
        threads_per_block_2d = (32, 32)

        # 全局随机矩阵生成
        np.random.seed(1)
        cp.random.seed(1)
        Trading_days = 252  # 假设一年交易日数
        n = 20000  # 模拟路径数
        # 预先生成随机数（标准正态），形状至少满足 (Trading_days*10, n)，保证够用
        all_simu_sample = np.random.normal(size=(Trading_days * 10, n)).astype(np.float32)

        # 生成get_cb_delta中的random2
        random = np.random.random(size=(Trading_days * 10, n)).astype(np.float32)

        pre_generated_random = all_simu_sample

        # *** 多进程计算每一天的期权价格
        # 多进程准备
        to_do_codes = []
        for bond_code in bond_data0.index:
            try:
                # 尝试提取该转债的截面数据，否则跳过（之前已处理的空值）
                bond_data1 = bond_data0.loc[bond_code]
                stock_code = bond_data1['正股代码']
                stock_data1 = stock_data0.loc[stock_code]

                discount_data1 = pd.DataFrame(
                    {'riskfree': rf.iloc[-1].tolist(), 'cashflow': cashflow.loc[bond_code].tolist()},
                    index=range(1, 7)).T
                discount_data1 = pd.concat([discount_data1, discount_rate])
                check = discount_data1.loc[bond_data1['债券最新评级']]
            except:
                continue

            # 合并过去30天的时间序列数据
            day_data1 = pd.concat([day_price30[stock_code], day_conv30[bond_code], day_call30[bond_code],
                                   day_put30[bond_code], day_reset30[bond_code]], axis=1)
            day_data1.columns = ['正股股价', '转债转股价', '赎回触发价', '回售触发价', '下修触发价']
            to_do_codes.append((date, bond_code, stock_code, bond_data1, stock_data1, discount_data1, day_data1,
                                trade_dates, rf_option, last_coupon, n, all_simu_sample, random, resetprice_threshold,
                                window, threads_per_block_1d, threads_per_block_2d))

        # 多进程开始操作
        from concurrent.futures import ProcessPoolExecutor, as_completed
        total_tasts = 4
        total_cb_value = pd.DataFrame()
        while len(to_do_codes) != 0:
            to_do = to_do_codes[:total_tasts]

            with ProcessPoolExecutor(max_workers=total_tasts) as t:
                works = [t.submit(get_cb_delta, *arg) for arg in to_do]
                for w in as_completed(works):
                    cb_value = w.result()
                    cb_value['截止目前所耗时间'] = T0.time()
                    total_cb_value = pd.concat([total_cb_value, cb_value])

            total_cb_value['总耗时'] = T0.time()
            total_cb_value.to_csv("D://OneDrive//python_auto//gpx//课题-转债估值-MC//结果//{}.csv".format(date),
                                  encoding='GB18030')
            to_do_codes = to_do_codes[total_tasts:]

        T0.now()
        total_cb_value.to_csv("D://OneDrive//python_auto//gpx//课题-转债估值-MC//结果//{}.csv".format(date), encoding='GB18030')


# %% 手动运行程序
if __name__ == '__main__':
    cal_start_day = str(20250903)
    cal_end_day = str(20250903)
    main()

'''
# 计算单券转债价值（check，可注释化）
cal_start_day = str(20250903)
cal_end_day = str(20250903)
cal_start_day = cal_end_day
os.chdir("D:\转债数据集合\转债数据\\")
alltradedays = pd.read_excel("D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\\alltradedays.xlsx")
alltradedays.columns = ['tradeday']
alltradedays.sort_values(by='tradeday', inplace=True)
alltradedays['tradeday'] = alltradedays['tradeday'].astype(str)
alltradedays['tradeday'] = pd.to_datetime(alltradedays['tradeday'])
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 20)

rf_option = 1  # 1：信用债收益率，0：国债收益率

last_coupon = pd.read_excel("D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\\last_coupon.xlsx",
                            index_col='index')

trade_dates = pd.read_excel(r"D:\OneDrive\python_auto\gpx\课题-转债估值-MC\data_sourcing\交易日.xlsx",
                            index_col=0).set_index('tradeday', drop=False)
time_list = trade_dates.loc[cal_start_day:cal_end_day, 'tradeday'].apply(lambda a: a.strftime('%Y%m%d')).tolist()
date = cal_start_day
T0 = time_record("{}当天全部转债".format(date))
data_path = "D://转债数据集合//转债数据//{}".format(date)
# 获取面板数据
rf = pd.read_excel(data_path + "//可转债信息//国债收益率.xlsx", index_col=0)
discount_rate = pd.read_excel(data_path + "//可转债信息//同等级企业债券收益率.xlsx", index_col=0)
# 获取截面数据
start_price = pd.read_excel(data_path + "//正股信息//正股最新交易日价格.xlsx", index_col=0)
statistics = pd.read_excel(data_path + "//正股信息//statistics.xlsx", index_col=0)
last_bps = pd.read_excel(data_path + "//正股信息//正股最新每股净资产.xlsx", index_col=0)
cbdata = pd.read_excel(data_path + "//可转债信息//可转债基本信息.xlsx", index_col=0)
cashflow = pd.read_excel(data_path + "//可转债信息//现金流.xlsx", index_col=0)
resetdata = pd.read_excel(data_path + "//可转债信息//下修条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
calldata = pd.read_excel(data_path + "//可转债信息//赎回条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
putdata = pd.read_excel(data_path + "//可转债信息//回售条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
convdata = pd.read_excel(data_path + "//可转债信息//转股条款.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
trigdata = pd.read_excel(data_path + "//可转债信息//下修赎回重启日.xlsx", index_col=1).drop('Unnamed: 0', axis=1)
# 合并正股数据
last_bps = last_bps[['S_INFO_WINDCODE', 'S_FA_BPS']]
last_bps.set_index('S_INFO_WINDCODE', inplace=True)
stock_data0 = pd.concat([start_price, statistics, last_bps], axis=1)
stock_data0.columns = ['最新价格', '收益率均值', '收益率波动', '最新每股净资产']
# 合并转债数据，并去除空值转债
cbdata = cbdata[~cbdata.index.duplicated(keep='first')]
resetdata = resetdata[~resetdata.index.duplicated(keep='first')]
calldata = calldata[~calldata.index.duplicated(keep='first')]
putdata = putdata[~putdata.index.duplicated(keep='first')]
convdata = convdata[~convdata.index.duplicated(keep='first')]
trigdata = trigdata[~trigdata.index.duplicated(keep='first')]
bond_data0 = pd.concat([cbdata, resetdata, calldata, putdata, convdata, trigdata], axis=1)
# 获取序列数据
day_price30 = pd.read_excel(data_path + "//正股信息//30天前股价.xlsx", index_col=0)
day_conv30 = pd.read_excel(data_path + "//可转债信息//过去30天的转股价序列.xlsx", index_col=0)
day_call30 = pd.read_excel(data_path + "//可转债信息//30天前赎回触发价.xlsx", index_col=0)
day_put30 = pd.read_excel(data_path + "//可转债信息//30天前回售触发价.xlsx", index_col=0)
day_reset30 = pd.read_excel(data_path + "//可转债信息//30天前下修触发价.xlsx", index_col=0)
# 全局变量设置
resetprice_threshold = 1.05  # 触发下修情形时，在两个孰大值上上乘的比例
window = 121  # 条款信号的间歇期
threads_per_block_1d = 512  # GPU参数设置
threads_per_block_2d = (32, 32)
# 全局随机矩阵生成
np.random.seed(1)
cp.random.seed(1)
Trading_days = 252  # 假设一年交易日数
n = 20000  # 模拟路径数
# 预先生成随机数（标准正态），形状至少满足 (Trading_days*10, n)，保证够用
all_simu_sample = np.random.normal(size=(Trading_days * 10, n)).astype(np.float32)
# 生成get_cb_delta中的random2
random = np.random.random(size=(Trading_days * 10, n)).astype(np.float32)
pre_generated_random = all_simu_sample
    
def cal_single_cb(bond_code):
    # bond_code = '127089.SZ'
    all_simu_sample = np.random.normal(size=(Trading_days * 10, n)).astype(np.float32)
    to_do_codes = []    
    bond_data1 = bond_data0.loc[bond_code]
    stock_code = bond_data1['正股代码']
    stock_data1 = stock_data0.loc[stock_code]
    discount_data1 = pd.DataFrame({'riskfree': rf.iloc[-1].tolist(), 'cashflow': cashflow.loc[bond_code].tolist()}, index=range(1, 7)).T
    discount_data1 = pd.concat([discount_data1, discount_rate])
    check = discount_data1.loc[bond_data1['债券最新评级']]
    day_data1 = pd.concat([day_price30[stock_code], day_conv30[bond_code], day_call30[bond_code],
                           day_put30[bond_code], day_reset30[bond_code]], axis=1)
    day_data1.columns = ['正股股价', '转债转股价', '赎回触发价', '回售触发价', '下修触发价']
    to_do_codes.append((date, bond_code, stock_code, bond_data1, stock_data1, discount_data1, day_data1, trade_dates,
    rf_option, last_coupon, n, all_simu_sample, random, resetprice_threshold, window, threads_per_block_1d,
    threads_per_block_2d))

    list=[date, bond_code, stock_code, bond_data1, stock_data1, discount_data1, day_data1, trade_dates, rf_option,
          last_coupon, n, pre_generated_random, random, resetprice_threshold, window, threads_per_block_1d,
          threads_per_block_2d]
    for i in range(len(to_do_codes[0])):
        list[i]=to_do_codes[0][i]
    result1 = get_cb_delta(*to_do_codes[0])
    return result1

cb_value = cal_single_cb('113065.SH')

total_start = time.time()  # 记录总开始时间
df = pd.DataFrame()
for i in range(0,100):
    start_time = time.time()
    tmp_values = cal_single_cb('123161.SZ')
    df = pd.concat([df,tmp_values])
    end_time = time.time()
    loop_time = end_time - start_time
    print(f"第 {i} 次循环耗时: {loop_time:.2f} 秒")
total_time = time.time() - total_start  # 计算总耗时
print(f"总耗时: {total_time:.2f} 秒")
'''