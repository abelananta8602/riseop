from django import template

register = template.Library()

@register.filter(name='enumerate')
def do_enumerate(value):
    return enumerate(value)

@register.filter(name='index')
def index(sequence, position):
    try:
        return sequence[int(position)]
    except (IndexError, TypeError, ValueError):
        return ''