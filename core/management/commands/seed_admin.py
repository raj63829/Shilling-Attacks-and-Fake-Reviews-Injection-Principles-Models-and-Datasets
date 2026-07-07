from django.core.management.base import BaseCommand
from django.contrib.auth.models import User


class Command(BaseCommand):
    help = 'Creates the default admin superuser (admin/admin123) if it does not already exist.'

    def handle(self, *args, **options):
        if User.objects.filter(username='admin').exists():
            self.stdout.write(self.style.WARNING('Admin user already exists. Skipping.'))
            return

        User.objects.create_superuser(username='admin', email='admin@shieldreview.local', password='admin123')
        self.stdout.write(self.style.SUCCESS('Created default admin user -> username: admin / password: admin123'))
