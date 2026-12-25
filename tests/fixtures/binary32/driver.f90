! The kernel's operands and results as hex: what the translation must
! reproduce from the same operands, bit for bit.
program driver
  use skernel
  implicit none
  integer, parameter :: n = 43
  real(sp) :: x(n), y(n), r(n, 6), v(n), s
  real(dp) :: d
  integer :: i, j
  do i = 1, n
    x(i) = (i - 20.5) * 1.37 / 3
    y(i) = cos(real(i)) * 4.1 - 0.3
  end do
  d = 1.0d0 / 3.0d0
  gain = 0.15
  call smix(n, x, y, d, r, s)
  call sarr(n, x, v)
  do i = 1, n
    write(*, '(a,Z8.8,1x,Z8.8)') 'xy ', x(i), y(i)
    do j = 1, 6
      write(*, '(a,Z8.8)') 'r ', r(i, j)
    end do
    write(*, '(a,Z8.8)') 'v ', v(i)
  end do
  write(*, '(a,Z8.8)') 's ', s
  write(*, '(a,Z8.8)') 'acc ', acc
  do i = 1, 4
    write(*, '(a,Z8.8)') 'tab ', tab(i)
  end do
end program driver
