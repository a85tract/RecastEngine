! real(4) as binary32: default REAL and real(4) dummies, locals, a result and
! module state; literals of the default kind; an integer operand converted;
! a real(8) operand widening the operation; the libm intrinsics; an integer
! power, a real power; stores rounding to single.
module skernel
  implicit none
  integer, parameter :: sp = selected_real_kind(6)
  integer, parameter :: dp = selected_real_kind(12)
  real(sp) :: acc = 0.2904_sp
  real :: gain
  real(sp) :: tab(4)
contains
  subroutine smix(n, x, y, d, r, s)
    integer, intent(in) :: n
    real(sp), intent(in) :: x(n), y(n)
    real(dp), intent(in) :: d
    real(sp), intent(out) :: r(n, 6)
    real, intent(out) :: s
    integer :: i
    real :: t, u
    real(dp) :: w8
    s = 0.0
    do i = 1, n
      t = x(i) * 0.1 + y(i) / 3.0 - 1.0e-3 * i
      u = exp(t) + log(abs(y(i)) + 0.5) * sin(x(i)) - cos(t)**2
      r(i, 1) = u
      r(i, 2) = atan2(x(i), y(i)) + sqrt(abs(t)) + abs(x(i))**0.3_sp + x(i)**i
      w8 = t
      r(i, 3) = tanh(t) * d + t + (w8 * w8 - t * t) * 1.0d6
      r(i, 4) = scale3(t) - real(i) / 7 + gain
      r(i, 5) = acos(t / 9) * atan(u) + log10(abs(u) + 1.0) + sinh(t / 4) * cosh(t / 5)
      r(i, 6) = max(t, u) / min(abs(t), 0.25) + mod(u, 0.7) + sign(1.5, t) + tan(t / 4)
      s = s + r(i, 1) * acc
    end do
    acc = acc + s / n
    tab = x(1:4) * 2.5 + real(n)
    r(:, 4) = r(:, 4) + (acc - 0.1) / 7 * (/(i, i = 1, n)/)
  end subroutine smix

  function scale3(v) result(w)
    real, intent(in) :: v
    real :: w
    real(sp), dimension(3), parameter :: coef = (/ 0.7432, 4.5563e-3, -2.8697e-5 /)
    real(sp), parameter :: lift = 0.1234567
    w = v * v / 7.0 + 1.0 / 3.0 + 3 * v + v * 0.2904_sp
    w = w + coef(1) + v * (coef(2) + v * coef(3)) - lift * v
  end function scale3

  subroutine sarr(n, x, r)
    integer, intent(in) :: n
    real(sp), intent(in) :: x(n)
    real(sp), intent(out) :: r(n)
    r = exp(x) * 0.5 + log(abs(x) + 1.0) - sin(x) * cos(x)
  end subroutine sarr
end module skernel
