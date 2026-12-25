program driver_user
  use quser
  implicit none
  real(ark) :: e(4)
  integer :: i
  call angles(e)
  do i = 1, 4
    write(*, '(a,Z32.32)') 'e ', e(i)
  end do
end program driver_user
