! A real(16) kernel: every operation a binary128 translation has to get
! bit for bit -- literals of the kind, a constant folded in it, + - * /,
! EXP, LOG, SQRT, SIN, COS, ATAN2, an integer power (literal and variable),
! a real power, and the conversions to real(8) and INTEGER on the store.
module qkernel
  implicit none
  integer, parameter :: ark = selected_real_kind(25)
  integer, parameter :: rk = selected_real_kind(12)
  real(ark), parameter :: pi = 4.0_ark * atan2(1.0_ark, 1.0_ark)
contains
  subroutine qmix(n, x, y, d, k)
    integer, intent(in) :: n
    real(ark), intent(in) :: x(n)
    real(ark), intent(out) :: y(n, 7)
    real(rk), intent(out) :: d(n)
    integer, intent(out) :: k(n)
    real(ark) :: t, u
    integer :: i
    do i = 1, n
      t = x(i) * 0.1_ark + pi
      u = abs(x(i)) + 1.5_ark
      y(i, 1) = exp(t / 7)
      y(i, 2) = log(u)
      y(i, 3) = sqrt(u)
      y(i, 4) = t**3 + u**i
      y(i, 5) = u**(t / 5)
      y(i, 6) = sin(t) * cos(u) + atan2(t, u)
      y(i, 7) = real(i, ark) / 3 + 1.0e-30_ark
      d(i) = t / 3
      k(i) = int(t * 1000)
    end do
  end subroutine qmix
end module qkernel
