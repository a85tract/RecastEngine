! The kernel's operands and results as hex: what the translation must
! reproduce from the same operands, bit for bit.
program driver
  use qkernel
  implicit none
  integer, parameter :: n = 40
  real(ark) :: x(n), y(n, 7)
  real(rk) :: d(n)
  integer :: k(n), i, j
  do i = 1, n
    x(i) = (i - 20.5_ark) * 1.37_ark / 3
  end do
  call qmix(n, x, y, d, k)
  do i = 1, n
    write(*, '(a,Z32.32)') 'x ', x(i)
    do j = 1, 7
      write(*, '(a,Z32.32)') 'y ', y(i, j)
    end do
    write(*, '(a,Z16.16)') 'd ', d(i)
    write(*, '(a,Z8.8)') 'k ', k(i)
  end do
end program driver
