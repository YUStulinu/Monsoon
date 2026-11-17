!> Hydrostatic primitive equations in sigma coordinates on the cubed sphere.
!> Prognostic: the wind as a 3D Cartesian vector tangent to the sphere,
!> temperature, specific humidity (advected) and surface pressure.
!>
!>   dV/dt  = -(zeta + f) r x V - grad(K + Phi) - R T grad(ln ps) - sdot dV/dsigma
!>   dT/dt  = -V.grad T - sdot dT/dsigma + kappa T omega / p
!>   dq/dt  = -V.grad q - sdot dq/dsigma
!>   dps/dt = -sum_k div(ps V_k) dsigma_k
!>
!> Fourth-order centred differences on each face, RK3 (Wicker-Skamarock),
!> and del^4 hyperdiffusion after each step.
module dynamics
  use grid
  implicit none
  real(dp), parameter :: rd = 287.04_dp, cp = 1004.64_dp, kappa = rd / cp

  integer :: nlev = 0
  real(dp), allocatable :: sh(:), sf(:), ds(:)  ! half levels (0..nlev), full levels, thicknesses
  real(dp) :: nu4 = 1.0e15_dp
  ! the state, with halos
  real(dp), allocatable :: vx(:, :, :, :), vy(:, :, :, :), vz(:, :, :, :), tt(:, :, :, :), qq(:, :, :, :)
  real(dp), allocatable :: ps(:, :, :), phis(:, :, :)

contains

  subroutine dyn_init(nl, sigma_half)
    integer, intent(in) :: nl
    real(dp), intent(in) :: sigma_half(0:nl)
    nlev = nl
    if (allocated(sh)) deallocate(sh, sf, ds, vx, vy, vz, tt, qq, ps, phis)
    allocate(sh(0:nl), sf(nl), ds(nl))
    sh = sigma_half
    sf = 0.5_dp * (sh(0:nl - 1) + sh(1:nl))
    ds = sh(1:nl) - sh(0:nl - 1)
    allocate(vx(1 - h:n + h, 1 - h:n + h, 6, nl), vy(1 - h:n + h, 1 - h:n + h, 6, nl), vz(1 - h:n + h, 1 - h:n + h, 6, nl))
    allocate(tt(1 - h:n + h, 1 - h:n + h, 6, nl), qq(1 - h:n + h, 1 - h:n + h, 6, nl))
    allocate(ps(1 - h:n + h, 1 - h:n + h, 6), phis(1 - h:n + h, 1 - h:n + h, 6))
    vx = 0; vy = 0; vz = 0; tt = 250; qq = 0; ps = 1.0e5_dp; phis = 0
  end subroutine

  subroutine exchange_state(ux, uy, uz, t, q, p)
    real(dp), intent(inout) :: ux(1 - h:, 1 - h:, :, :), uy(1 - h:, 1 - h:, :, :), uz(1 - h:, 1 - h:, :, :)
    real(dp), intent(inout) :: t(1 - h:, 1 - h:, :, :), q(1 - h:, 1 - h:, :, :), p(1 - h:, 1 - h:, :)
    integer :: k
    !$omp parallel do schedule(static)
    do k = 1, nlev
      call exchange(ux(:, :, :, k))
      call exchange(uy(:, :, :, k))
      call exchange(uz(:, :, :, k))
      call exchange(t(:, :, :, k))
      call exchange(q(:, :, :, k))
    end do
    !$omp end parallel do
    call exchange(p)
  end subroutine

  !> geopotential at full levels from the hydrostatic equation (all points, halos included)
  subroutine geopotential(t, p, phi)
    real(dp), intent(in) :: t(1 - h:, 1 - h:, :, :), p(1 - h:, 1 - h:, :)
    real(dp), intent(out) :: phi(1 - h:, 1 - h:, :, :)
    real(dp) :: below(1 - h:n + h, 1 - h:n + h, 6)
    integer :: k
    below = phis
    do k = nlev, 1, -1
      phi(:, :, :, k) = below + rd * t(:, :, :, k) * log(sh(k) / sf(k))
      if (k > 1) below = below + rd * t(:, :, :, k) * log(sh(k) / sh(k - 1))
    end do
  end subroutine

  !> the tendencies of the state (interior points); the state's halos must be filled
  subroutine tendencies(ux, uy, uz, t, q, p, fx, fy, fz, ft, fq, fp)
    real(dp), intent(in) :: ux(1 - h:, 1 - h:, :, :), uy(1 - h:, 1 - h:, :, :), uz(1 - h:, 1 - h:, :, :)
    real(dp), intent(in) :: t(1 - h:, 1 - h:, :, :), q(1 - h:, 1 - h:, :, :), p(1 - h:, 1 - h:, :)
    real(dp), intent(out) :: fx(1 - h:, 1 - h:, :, :), fy(1 - h:, 1 - h:, :, :), fz(1 - h:, 1 - h:, :, :)
    real(dp), intent(out) :: ft(1 - h:, 1 - h:, :, :), fq(1 - h:, 1 - h:, :, :), fp(1 - h:, 1 - h:, :)
    real(dp), allocatable :: div(:, :, :, :), sdot(:, :, :, :), phi(:, :, :, :), flx(:, :, :), fly(:, :, :), ken(:, :, :), lnp(:, :, :)
    real(dp), allocatable :: cova(:, :, :), covb(:, :, :)
    real(dp) :: v(3), r(3), g(3), gp(3), gt(3), gq(3), zeta, a, b, vadv(5), up(5), dn(5), cur(5), dsu, dsd, omp, sdk
    integer :: i, j, f, k

    allocate(div(n, n, 6, nlev), sdot(n, n, 6, 0:nlev), phi(1 - h:n + h, 1 - h:n + h, 6, nlev))
    allocate(lnp(1 - h:n + h, 1 - h:n + h, 6))
    lnp = log(p)
    ! horizontal mass-flux divergence per level
    !$omp parallel do private(flx, fly, i, j, f, v) schedule(static)
    do k = 1, nlev
      allocate(flx(1 - h:n + h, 1 - h:n + h, 6), fly(1 - h:n + h, 1 - h:n + h, 6))
      do f = 1, 6
        do j = 1 - h, n + h
          do i = 1 - h, n + h
            v = [ux(i, j, f, k), uy(i, j, f, k), uz(i, j, f, k)]
            flx(i, j, f) = sqg(i, j, f) * p(i, j, f) * dot_product(v, ka(:, i, j, f))
            fly(i, j, f) = sqg(i, j, f) * p(i, j, f) * dot_product(v, kb(:, i, j, f))
          end do
        end do
      end do
      do f = 1, 6
        do j = 1, n
          do i = 1, n
            div(i, j, f, k) = (dda(flx, i, j, f) + ddb(fly, i, j, f)) / sqg(i, j, f)
          end do
        end do
      end do
      deallocate(flx, fly)
    end do
    !$omp end parallel do
    ! surface pressure tendency and ps * sigma-dot at half levels
    fp = 0
    do k = 1, nlev
      fp(1:n, 1:n, :) = fp(1:n, 1:n, :) - div(:, :, :, k) * ds(k)
    end do
    sdot(:, :, :, 0) = 0
    do k = 1, nlev
      sdot(:, :, :, k) = sdot(:, :, :, k - 1) - div(:, :, :, k) * ds(k)
    end do
    do k = 1, nlev
      sdot(:, :, :, k) = sdot(:, :, :, k) - sh(k) * fp(1:n, 1:n, :)
    end do
    sdot(:, :, :, nlev) = 0
    call geopotential(t, p, phi)

    !$omp parallel do private(ken, cova, covb, i, j, f, v, r, g, gp, gt, gq, zeta, a, b, vadv, up, dn, cur, dsu, dsd, omp, sdk) schedule(static)
    do k = 1, nlev
      allocate(ken(1 - h:n + h, 1 - h:n + h, 6), cova(1 - h:n + h, 1 - h:n + h, 6), covb(1 - h:n + h, 1 - h:n + h, 6))
      do f = 1, 6
        do j = 1 - h, n + h
          do i = 1 - h, n + h
            v = [ux(i, j, f, k), uy(i, j, f, k), uz(i, j, f, k)]
            ken(i, j, f) = 0.5_dp * dot_product(v, v) + phi(i, j, f, k)
            cova(i, j, f) = dot_product(v, ca(:, i, j, f))
            covb(i, j, f) = dot_product(v, cb(:, i, j, f))
          end do
        end do
      end do
      do f = 1, 6
        do j = 1, n
          do i = 1, n
            v = [ux(i, j, f, k), uy(i, j, f, k), uz(i, j, f, k)]
            r = pos(:, i, j, f)
            zeta = (dda(covb, i, j, f) - ddb(cova, i, j, f)) / sqg(i, j, f)
            g = dda(ken, i, j, f) * ka(:, i, j, f) + ddb(ken, i, j, f) * kb(:, i, j, f)
            gp = dda(lnp, i, j, f) * ka(:, i, j, f) + ddb(lnp, i, j, f) * kb(:, i, j, f)
            a = dda(t(:, :, :, k), i, j, f)
            b = ddb(t(:, :, :, k), i, j, f)
            gt = a * ka(:, i, j, f) + b * kb(:, i, j, f)
            a = dda(q(:, :, :, k), i, j, f)
            b = ddb(q(:, :, :, k), i, j, f)
            gq = a * ka(:, i, j, f) + b * kb(:, i, j, f)
            ! vertical advection by sigma-dot (the mean of the two half levels' terms)
            cur = [v(1), v(2), v(3), t(i, j, f, k), q(i, j, f, k)]
            vadv = 0
            if (k > 1) then
              up = [ux(i, j, f, k - 1), uy(i, j, f, k - 1), uz(i, j, f, k - 1), t(i, j, f, k - 1), q(i, j, f, k - 1)]
              dsu = sf(k) - sf(k - 1)
              vadv = vadv + 0.5_dp * sdot(i, j, f, k - 1) * (cur - up) / dsu
            end if
            if (k < nlev) then
              dn = [ux(i, j, f, k + 1), uy(i, j, f, k + 1), uz(i, j, f, k + 1), t(i, j, f, k + 1), q(i, j, f, k + 1)]
              dsd = sf(k + 1) - sf(k)
              vadv = vadv + 0.5_dp * sdot(i, j, f, k) * (dn - cur) / dsd
            end if
            vadv = vadv / p(i, j, f)
            ! momentum, projected on the tangent plane
            g = -(zeta + fcor(i, j, f)) * cross(r, v) - g - rd * t(i, j, f, k) * gp - vadv(1:3)
            g = g - r * dot_product(g, r)
            fx(i, j, f, k) = g(1)
            fy(i, j, f, k) = g(2)
            fz(i, j, f, k) = g(3)
            ! omega / p = (sigma (dps/dt + V.grad ps) + ps sdot) / (sigma ps) at the full level
            sdk = 0.5_dp * (sdot(i, j, f, k - 1) + sdot(i, j, f, k))
            omp = (sf(k) * (fp(i, j, f) + p(i, j, f) * dot_product(v, gp)) + sdk) / (sf(k) * p(i, j, f))
            ft(i, j, f, k) = -dot_product(v, gt) - vadv(4) + kappa * t(i, j, f, k) * omp
            fq(i, j, f, k) = -dot_product(v, gq) - vadv(5)
          end do
        end do
      end do
      deallocate(ken, cova, covb)
    end do
    !$omp end parallel do
  end subroutine

  !> del^2 of a field with filled halo, into the interior of out: the gradient
  !> as a 3D vector (exchanged like the wind), then its divergence
  subroutine laplacian(a, out)
    real(dp), intent(in) :: a(1 - h:, 1 - h:, :)
    real(dp), intent(out) :: out(1 - h:, 1 - h:, :)
    real(dp), allocatable :: g(:, :, :, :), fa(:, :, :), fb(:, :, :)
    real(dp) :: v(3)
    integer :: i, j, f, c
    allocate(g(1 - h:n + h, 1 - h:n + h, 6, 3), fa(1 - h:n + h, 1 - h:n + h, 6), fb(1 - h:n + h, 1 - h:n + h, 6))
    g = 0
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          v = dda(a, i, j, f) * ka(:, i, j, f) + ddb(a, i, j, f) * kb(:, i, j, f)
          g(i, j, f, :) = v
        end do
      end do
    end do
    do c = 1, 3
      call exchange(g(:, :, :, c))
    end do
    do f = 1, 6
      do j = 1 - h, n + h
        do i = 1 - h, n + h
          v = g(i, j, f, :)
          fa(i, j, f) = sqg(i, j, f) * dot_product(v, ka(:, i, j, f))
          fb(i, j, f) = sqg(i, j, f) * dot_product(v, kb(:, i, j, f))
        end do
      end do
    end do
    out = 0
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          out(i, j, f) = (dda(fa, i, j, f) + ddb(fb, i, j, f)) / sqg(i, j, f)
        end do
      end do
    end do
  end subroutine

  !> the compact 5-point Laplacian over the cell area: unlike del^2 built from
  !> centred first derivatives, it sees (and damps) the 2-cell checkerboard
  !> that a collocated grid lets grow, which matters most at the cube corners
  subroutine laplacian5(a, out)
    real(dp), intent(in) :: a(1 - h:, 1 - h:, :)
    real(dp), intent(out) :: out(1 - h:, 1 - h:, :)
    integer :: i, j, f
    out = 0
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          out(i, j, f) = (a(i + 1, j, f) + a(i - 1, j, f) + a(i, j + 1, f) + a(i, j - 1, f) - 4 * a(i, j, f)) &
            / (sqg(i, j, f) * dab * dab)
        end do
      end do
    end do
  end subroutine

  !> a <- a - dt nu4 del^4 a (fills the halo first)
  subroutine hyperdiffuse(a, coef)
    real(dp), intent(inout) :: a(1 - h:, 1 - h:, :)
    real(dp), intent(in) :: coef
    real(dp), allocatable :: l1(:, :, :), l2(:, :, :)
    allocate(l1(1 - h:n + h, 1 - h:n + h, 6), l2(1 - h:n + h, 1 - h:n + h, 6))
    call exchange(a)
    call laplacian5(a, l1)
    call exchange(l1)
    call laplacian5(l1, l2)
    a(1:n, 1:n, :) = a(1:n, 1:n, :) - coef * l2(1:n, 1:n, :)
  end subroutine

  !> nsteps steps of RK3 with dt, then hyperdiffusion
  subroutine dyn_run(dt, nsteps)
    real(dp), intent(in) :: dt
    integer, intent(in) :: nsteps
    real(dp), allocatable, dimension(:, :, :, :) :: x0, y0, z0, t0, q0, fx, fy, fz, ft, fq, wx, wy, wz, wt, wq
    real(dp), allocatable, dimension(:, :, :) :: p0, fp, wp
    real(dp) :: frac(3), r(3), v(3), coef
    integer :: s, st, k, i, j, f
    frac = [1.0_dp / 3, 0.5_dp, 1.0_dp]
    allocate(x0, y0, z0, t0, q0, fx, fy, fz, ft, fq, wx, wy, wz, wt, wq, mold=vx)
    allocate(p0, fp, wp, mold=ps)
    fx = 0; fy = 0; fz = 0; ft = 0; fq = 0; fp = 0
    do s = 1, nsteps
      x0 = vx; y0 = vy; z0 = vz; t0 = tt; q0 = qq; p0 = ps
      wx = vx; wy = vy; wz = vz; wt = tt; wq = qq; wp = ps
      do st = 1, 3
        call exchange_state(wx, wy, wz, wt, wq, wp)
        call tendencies(wx, wy, wz, wt, wq, wp, fx, fy, fz, ft, fq, fp)
        wx = x0 + frac(st) * dt * fx
        wy = y0 + frac(st) * dt * fy
        wz = z0 + frac(st) * dt * fz
        wt = t0 + frac(st) * dt * ft
        wq = q0 + frac(st) * dt * fq
        wp = p0 + frac(st) * dt * fp
      end do
      vx = wx; vy = wy; vz = wz; tt = wt; qq = wq; ps = wp
      ! del^4 damping, stronger in the top two levels (a sponge)
      !$omp parallel do private(coef) schedule(static)
      do k = 1, nlev
        coef = dt * nu4
        if (k <= 2) coef = coef * (5 - 2 * k)
        call hyperdiffuse(vx(:, :, :, k), coef)
        call hyperdiffuse(vy(:, :, :, k), coef)
        call hyperdiffuse(vz(:, :, :, k), coef)
        call hyperdiffuse(tt(:, :, :, k), coef)
        call hyperdiffuse(qq(:, :, :, k), coef)
      end do
      !$omp end parallel do
      call hyperdiffuse(ps, dt * nu4)
      ! keep the wind tangent to the sphere
      do k = 1, nlev
        do f = 1, 6
          do j = 1, n
            do i = 1, n
              r = pos(:, i, j, f)
              v = [vx(i, j, f, k), vy(i, j, f, k), vz(i, j, f, k)]
              v = v - r * dot_product(v, r)
              vx(i, j, f, k) = v(1); vy(i, j, f, k) = v(2); vz(i, j, f, k) = v(3)
            end do
          end do
        end do
      end do
      qq = max(qq, 0.0_dp)
    end do
  end subroutine

end module dynamics
