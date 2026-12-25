! Another module's kind-16 constant read in binary128 arithmetic, and as an
! element of an array constructor (Duo's symmetryinitialize, C2V branch:
! p2 = 0.5_ark*pi; sym%euler(2,:) = (/pi, o, o/)).
module quser
  use qkernel, only: ark, pi
  implicit none
contains
  subroutine angles(e)
    real(ark), intent(out) :: e(4)
    real(ark) :: o, p2
    o = 0.0_ark
    p2 = 0.5_ark * pi
    e(1:3) = (/ pi, p2, o /)
    e(4) = sqrt(pi) + p2 / 3
  end subroutine angles
end module quser
