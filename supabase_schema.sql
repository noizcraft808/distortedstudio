-- Distorted Studio - Supabase Abonelik & Kullanici Plani Tablosu
-- Bu kodu Supabase -> SQL Editor icinde yapistirip RUN butonuna basin.

create table if not exists public.user_plans (
  user_id uuid primary key references auth.users(id) on delete cascade,
  email text not null,
  plan text not null default 'free' check (plan in ('free', 'pro_monthly', 'pro_yearly')),
  expires_at timestamptz,
  updated_at timestamptz not null default now()
);

alter table public.user_plans enable row level security;

create policy "Users can view own plan"
  on public.user_plans for select
  using (auth.uid() = user_id);

-- Yeni kayit olan her kullaniciya otomatik 'free' plan ata
create or replace function public.handle_new_user_plan()
returns trigger as $$
begin
  insert into public.user_plans (user_id, email, plan)
  values (new.id, coalesce(new.email, ''), 'free')
  on conflict (user_id) do nothing;
  return new;
end;
$$ language plpgsql security definer;

drop trigger if exists on_auth_user_created_plan on auth.users;
create trigger on_auth_user_created_plan
  after insert on auth.users
  for each row execute procedure public.handle_new_user_plan();
